# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent native contracts extracted from benchmark, without candidate imports.

The snapshot is pinned to the checked-in source hashes. Core/NVIDIA is the
collection policy. No tensor allocation occurs in grid(). Legacy generators
are accepted only when their AST proves exactly one call per shape; complex
iterators must supply the benchmark's tensor-free case interface.
"""

import ast
import copy
import dataclasses
import enum
import functools
import inspect
import itertools
import json
import math
from pathlib import Path
import random
import types
import typing

import torch


@functools.lru_cache(maxsize=1)
def _data():
    return json.loads(Path(__file__).with_name('_common_generator_data.json').read_text())


class ContractUnavailable(RuntimeError):
    """A contract cannot be reproduced without guessing."""


class BenchLevel(enum.Enum):
    CORE = 'core'
    COMPREHENSIVE = 'comprehensive'


class Benchmark:
    device = 'cuda'
    DEFAULT_METRICS = []
    DEFAULT_DTYPES = [torch.float16, torch.float32, torch.bfloat16]
    DEFAULT_SHAPES = [(1073741824,), (64, 64), (4096, 4096), (64, 512, 512), (1024, 1024, 1024)]
    DEFAULT_SHAPE_DESC = 'M, N'
    MAX_BACKWARD_ELEMENTS = 2**27
    EPS = 1e-7

    def __init__(self, op_name, torch_op=None, dtypes=None, is_backward=False, is_inplace=False, **kwargs):
        self.op_name = op_name
        if is_backward and '_backward' not in self.op_name:
            self.op_name += '_backward'
        self.torch_op = torch_op
        self.is_backward = is_backward
        self.is_inplace = is_inplace
        self.dtypes = dtypes if dtypes is not None else self.DEFAULT_DTYPES
        self.to_bench_dtypes = self.dtypes
        self.shapes = copy.deepcopy(self.DEFAULT_SHAPES)
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        self.shape_file = 'core_shapes.yaml'
        self._input_iter = None
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def set_shapes(self, shape_file_path=None):
        catalog = _data()['shape_config']
        entry = catalog.get(self.op_name)
        if entry is None:
            entry = next((catalog[c.__name__] for c in type(self).__mro__ if c.__name__ in catalog), {})
        self.shapes = [tuple(s) for s in entry.get('shapes', self.DEFAULT_SHAPES)]
        self.shape_desc = entry.get('shape_desc', self.DEFAULT_SHAPE_DESC)
        if self.is_backward and self.MAX_BACKWARD_ELEMENTS is not None:
            filtered = [s for s in self.shapes if math.prod(s) <= self.MAX_BACKWARD_ELEMENTS]
            if filtered:
                self.shapes = filtered

    def set_more_shapes(self):
        return []

    def supports_cases(self):
        return False

    def _case_id(self, dtype, ordinal):
        return f'{self.op_name}::core::{dtype}::{ordinal}'

    def _case_from_plan(self, dtype, ordinal, plan):
        return self._spec_type(case_id=self._case_id(dtype, ordinal), ordinal=ordinal, dtype=dtype, shape=plan.shape, params=plan.params, builder_args=(plan,))

    def unpack_to_args_kwargs(self, input_tuple):
        args, kwargs = [], {}
        for item in input_tuple:
            if isinstance(item, dict):
                kwargs.update(item)
            else:
                args.append(item)
        if self.is_backward:
            args = [a.requires_grad_(True) if torch.is_tensor(a) and torch.is_floating_point(a) else a for a in args]
        return tuple(args), kwargs


@functools.lru_cache(maxsize=1)
def _environment():
    data = _data()
    env = {name: getattr(typing, name) for name in dir(typing) if not name.startswith('_')}
    env.update(torch=torch, math=math, itertools=itertools, functools=functools, random=random,
               dataclass=dataclasses.dataclass, field=dataclasses.field, Enum=enum.Enum,
               Benchmark=Benchmark, device='cuda', vendor_name='nvidia', torch_device_fn=torch.cuda,
               MAX_BACKWARD_ELEMENTS=2**27, Config=types.SimpleNamespace(bench_level=BenchLevel.CORE, query=False, mm_layout=None))
    env['__name__'] = __name__
    const_env = dict(env)
    exec(compile(data['benchmark/consts.py'], '<baseline:consts>', 'exec'), const_env)
    consts = types.SimpleNamespace(**{k:v for k,v in const_env.items() if not k.startswith('__')})
    consts.BenchLevel = BenchLevel
    consts.DEFAULT_METRICS = []
    # NVIDIA supports int64; the source gates this append on backend support.
    consts.EXTRA_INT_DTYPES = list(consts.EXTRA_INT_DTYPES) + [torch.int64]
    env['consts'] = consts
    env['model_shapes'] = const_env['model_shapes']
    exec(compile(data['benchmark/cases.py'], '<baseline:cases>', 'exec'), env)
    env['Benchmark']._spec_type = env['BenchmarkCaseSpec']
    exec(compile(data['benchmark/utils.py'], '<baseline:utils>', 'exec'), env)
    env['utils'] = types.SimpleNamespace(**{k:env[k] for k in ['generate_tensor_input','binary_input_fn','unary_input_fn']})
    exec(compile(data['benchmark/gemm_shapes.py'], '<baseline:gemm_shapes>', 'exec'), env)
    # benchmark/base.py defines these alongside the classes, and 21 operator
    # snapshots call them as base.generate_tensor_input(...); without them the
    # pre-check raised AttributeError and the operator was skipped.
    base = types.SimpleNamespace(Benchmark=Benchmark, Config=env['Config'], BenchmarkCasePlan=env['BenchmarkCasePlan'], BenchmarkCaseSpec=env['BenchmarkCaseSpec'],
                                 generate_tensor_input=env['generate_tensor_input'], binary_input_fn=env['binary_input_fn'], unary_input_fn=env['unary_input_fn'])
    failures = {}
    for code in data['base_classes']:
        name = ast.parse(code).body[0].name
        try:
            exec(compile(code, '<baseline:base>', 'exec'), env)
            setattr(base, name, env[name])
        except (NameError, AttributeError, TypeError) as exc:
            failures[name] = str(exc)
    env['base'] = base
    env['_base_failures'] = failures
    return env


def _single_yield(code, function_name):
    """Prove a single unconditional yield inside the shape loop."""
    tree = ast.parse(code)
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function_name]
    for fn in matches:
        yields = [n for n in ast.walk(fn) if isinstance(n, (ast.Yield, ast.YieldFrom))]
        if len(yields) != 1 or isinstance(yields[0], ast.YieldFrom):
            continue
        target = yields[0]
        def ancestors(node, parents):
            if node is target:
                return parents
            for child in ast.iter_child_nodes(node):
                found = ancestors(child, parents+[node])
                if found is not None:
                    return found
            return None
        path = ancestors(fn, [])
        controls = [n for n in path if isinstance(n, (ast.For, ast.While, ast.If, ast.Try))]
        if function_name == 'get_input_iter':
            if len(controls) != 1 or not isinstance(controls[0], ast.For) or ast.unparse(controls[0].iter) != 'self.shapes':
                continue
        elif controls:
            continue
        if any(isinstance(n, ast.Return) for n in ast.walk(fn)):
            continue
        return True
    return False


def _legacy_safe(bench, variant):
    method = type(bench).get_input_iter
    name = method.__qualname__.split('.')[0]
    codes = [variant['code']] + _data()['base_classes']
    if name == 'GenericBenchmark' and bench.case_fn is None:
        return _single_yield(variant['code'], bench.input_fn.__name__)
    for code in codes:
        tree = ast.parse(code)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) or cls.name != name:
                continue
            if _single_yield(ast.unparse(cls), 'get_input_iter'):
                return True
            fn = next((n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_input_iter'),None)
            if fn is None:
                continue
            yields = [n for n in ast.walk(fn) if isinstance(n,(ast.Yield,ast.YieldFrom))]
            if len(yields)==1 and isinstance(yields[0],ast.YieldFrom):
                value = yields[0].value
                loops = [n for n in ast.walk(fn) if isinstance(n,(ast.For,ast.While,ast.If))]
                if len(loops)==1 and isinstance(loops[0],ast.For) and ast.unparse(loops[0].iter)=='self.shapes' and isinstance(value,ast.Call):
                    expression = ast.unparse(value.func)
                    target = getattr(bench,'input_fn',None) if expression=='self.input_fn' else method.__globals__.get(expression)
                    if callable(target):
                        return _single_yield(variant['code'],target.__name__)
    return False


def _legacy_count(bench, variant, dtype, shape):
    method_source = None
    try:
        method_source = next(n for code in [variant['code']] + _data()['base_classes'] for cls in ast.parse(code).body if isinstance(cls,ast.ClassDef) and cls.name==type(bench).get_input_iter.__qualname__.split('.')[0] for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_input_iter')
    except StopIteration:
        pass
    if method_source is not None and any(isinstance(n,ast.For) and ast.unparse(n.iter)=='self.DEFAULT_SHAPES' for n in ast.walk(method_source)):
        raise ContractUnavailable('Legacy generator ignores selected self.shapes; dedicated planner required')
    """Slice generator control flow into a tensor-free case counter.

    Only statements needed by loop bounds and branches survive. Tensor-derived
    control flow is refused rather than evaluated on guessed tensor values.
    """
    codes = [variant['code']] + _data()['base_classes'] + [_data()['benchmark/utils.py']]
    nodes = {}
    def collect_nodes(node,prefix=''):
        for child in getattr(node,'body',[]):
            if isinstance(child,ast.FunctionDef):
                key = prefix+child.name
                nodes[key] = child
                collect_nodes(child,key+'.<locals>.')
            elif isinstance(child,ast.ClassDef):
                collect_nodes(child,prefix+child.name+'.')
    for code in codes:
        collect_nodes(ast.parse(code))
    cache = {}
    def loads(node):
        return {n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
    def stores(node):
        return {n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    def sliced(statements, needed):
        result = []
        needed = set(needed)
        for statement in reversed(statements):
            node = copy.deepcopy(statement)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Yield):
                node.value.value = ast.Constant(None)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.YieldFrom):
                call = node.value.value
                if not isinstance(call,ast.Call):
                    raise ContractUnavailable('Yield-from requires a direct generator call')
                call.func = ast.Call(func=ast.Name(id='_plan_generator',ctx=ast.Load()),args=[call.func],keywords=[])
                needed |= loads(call)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                assigned = stores(node)
                if not assigned & needed:
                    continue
                needed = (needed-assigned) | loads(node.value)
            elif isinstance(node, ast.For):
                node.body, body_needed = sliced(node.body,needed)
                node.orelse, else_needed = sliced(node.orelse,needed)
                if not node.body and not node.orelse:
                    continue
                node.body = node.body or [ast.Pass()]
                needed |= (body_needed-stores(node.target)) | else_needed | loads(node.iter)
            elif isinstance(node, ast.If):
                if ast.unparse(node.test) == 'self.case_fn is not None':
                    selected = node.body if getattr(bench,'case_fn',None) is not None else node.orelse
                    selected, branch_needed = sliced(selected,needed)
                    needed |= branch_needed
                    result = selected + result
                    continue
                node.body, left = sliced(node.body,needed)
                node.orelse, right = sliced(node.orelse,needed)
                if not node.body and not node.orelse:
                    continue
                node.body = node.body or [ast.Pass()]
                needed |= left | right | loads(node.test)
            elif isinstance(node, (ast.Return, ast.Break, ast.Continue)):
                if isinstance(node,ast.Return) and node.value is not None:
                    raise ContractUnavailable('Value-returning legacy generator needs a dedicated planner')
            elif isinstance(node, ast.Expr) and isinstance(node.value,ast.Constant):
                continue
            else:
                if any(isinstance(n,(ast.Yield,ast.YieldFrom)) for n in ast.walk(node)):
                    raise ContractUnavailable('Unsupported legacy generator control flow')
                if isinstance(node,(ast.Try,ast.While,ast.With)):
                    raise ContractUnavailable('Unproven legacy generator control flow')
                continue
            result.insert(0,node)
        return result, needed
    class PureTorch:
        def __getattr__(self,name):
            value = getattr(torch,name)
            if isinstance(value,torch.dtype) or name in {'Tensor','dtype'}:
                return value
            raise ContractUnavailable('Tensor-dependent legacy case planning: torch.'+name)
    def plan(function):
        bound = getattr(function,'__self__',None)
        original = getattr(function,'__func__',function)
        if original in cache:
            compiled = cache[original]
        else:
            node = nodes.get(original.__qualname__)
            if node is None:
                raise ContractUnavailable('Planner source unavailable: '+original.__qualname__)
            node = copy.deepcopy(node)
            node.decorator_list = []
            node.body, _ = sliced(node.body,set())
            node.body = node.body or [ast.Pass()]
            env = dict(original.__globals__)
            if original.__closure__:
                env.update({key:cell.cell_contents for key,cell in zip(original.__code__.co_freevars,original.__closure__)})
            env['torch'] = PureTorch()
            env['_plan_generator'] = plan
            allowed = {'range','len','min','max','int','float','bool','tuple','list','set','dict','enumerate','zip','sorted','reversed','isinstance','getattr','hasattr','abs','sum','all','any','_plan_generator'}
            for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
                text = ast.unparse(call.func)
                if isinstance(call.func,ast.Call) and ast.unparse(call.func.func)=='_plan_generator':
                    continue
                if text in allowed or text.startswith(('math.','itertools.')) or text=='self.get_case_iter':
                    continue
                if isinstance(call.func,ast.Name) and text in nodes and inspect.isgeneratorfunction(env.get(text)):
                    call.func = ast.Call(func=ast.Name(id='_plan_generator',ctx=ast.Load()),args=[call.func],keywords=[])
                    continue
                raise ContractUnavailable('Unproven case-planner call: '+text)
            node.name = '_count_generator'
            module = ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
            exec(compile(module,'<baseline:legacy-case-plan>','exec'),env)
            compiled = env[node.name]
            cache[original] = compiled
        if bound is not None:
            return types.MethodType(compiled,bound)
        return compiled
    local = copy.copy(bench)
    local.shapes = [shape]
    return sum(1 for _ in plan(local.get_input_iter)(dtype))


def _describe(value):
    if torch.is_tensor(value):
        result = {'shape':list(value.shape), 'dtype':str(value.dtype), 'requires_grad':value.requires_grad}
        if value.layout == torch.strided:
            result['stride'] = list(value.stride())
        return result
    if isinstance(value, (list, tuple)):
        return [_describe(v) for v in value]
    if isinstance(value, dict):
        return {k:_describe(v) for k,v in value.items()}
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    # Convert SymInt to int for JSON serialization
    if hasattr(torch, 'SymInt') and isinstance(value, torch.SymInt):
        return int(value)
    return value


def _backward(out, inputs, grad):
    return torch.autograd.grad((out,), inputs, grad_outputs=(grad,), retain_graph=True)


class Contract:
    def __init__(self, name, namespace):
        self.name, self.namespace = name, namespace
        self.record = _data()['operators'][name]
        self.benches = []
        self.failure = self.record['reason']
        self.initialized = False
        self._cases = {}
        self._input_descriptions = {}

    def fail(self, exc):
        self.failure = str(exc)
        self.namespace['NATIVE_UNAVAILABLE_REASON'] = self.failure
        self.namespace['BASELINE_STATUS'] = 'UNSUPPORTED'
        self.benches = []

    def initialize(self):
        if self.initialized:
            return
        self.initialized = True
        if self.failure:
            return
        try:
            references = []
            for variant in self.record['variants']:
                env = dict(_environment())
                exec(compile(variant['code'], variant['source'], 'exec'), env)
                bench = eval(compile(variant['constructor'], variant['source'], 'eval'), env)
                if bench.op_name != self.name:
                    raise ContractUnavailable(f'Effective operator name differs: {bench.op_name}')
                bench.set_shapes('core_shapes.yaml')
                if not callable(bench.torch_op):
                    raise ContractUnavailable('Native reference is not callable')
                if not bench.supports_cases():
                    for dtype in bench.dtypes:
                        for shape in bench.shapes:
                            _legacy_count(bench,variant,dtype,shape)
                if not bench.dtypes or any(x is None for x in bench.dtypes):
                    raise ContractUnavailable('No concrete native dtype on this device')
                call = ast.parse(variant['constructor'], mode='eval').body
                ref = next((ast.unparse(k.value) for k in call.keywords if k.arg=='torch_op'), None)
                references.append((ref,bench.is_backward,bench.is_inplace))
                self.benches.append(bench)
            self.multiple_references = len(set(references)) != 1
            if len({(b.is_backward,b.is_inplace) for b in self.benches}) != 1:
                raise ContractUnavailable('Benchmark variants disagree on mutation/backward semantics')
            dtypes = list(dict.fromkeys(dtype for bench in self.benches for dtype in bench.dtypes))
            self.namespace['DTYPES'] = dtypes
            self.namespace['IS_INPLACE'] = self.benches[0].is_inplace
            self.namespace['BASELINE_STATUS'] = 'IMPLEMENTED_UNVERIFIED'
        except Exception as exc:
            self.fail(f'{type(exc).__name__}: {exc}')

    def cases(self, variant, dtype):
        key = (variant, dtype)
        if key not in self._cases:
            bench = self.benches[variant]
            if bench.supports_cases():
                self._cases[key] = list(bench.get_case_iter(dtype))
            else:
                self._cases[key] = [(shape,index) for shape in bench.shapes for index in range(_legacy_count(bench,self.record['variants'][variant],dtype,shape))]
        return self._cases[key]

    def native(self):
        self.initialize()
        if self.failure:
            return None
        if self.benches[0].is_backward:
            return _backward
        if self.multiple_references:
            return self._dispatch
        return self.benches[0].torch_op

    def _dispatch(self, *args, **kwargs):
        index = kwargs.pop('_baseline_variant')
        return self.benches[index].torch_op(*args, **kwargs)

    def grid(self):
        self.initialize()
        if self.failure:
            return []
        result = []
        try:
            for index, bench in enumerate(self.benches):
                for dtype in bench.dtypes:
                    for ordinal, case in enumerate(self.cases(index,dtype)):
                        shape = case.shape if bench.supports_cases() else (list(case[0]) if isinstance(case[0],(list,tuple)) else case[0])
                        result.append({'variant':index, 'case':ordinal, 'dtype':str(dtype), 'shape':shape})
        except Exception as exc:
            self.fail(f'Case planning failed: {type(exc).__name__}: {exc}')
            return []
        return result

    def unsupported_reason(self, binding, dtype):
        self.initialize()
        if self.failure:
            return self.failure
        if binding.get('dtype') != str(dtype):
            return 'Binding belongs to another benchmark dtype'
        return None

    def _build(self, binding, dtype, device):
        reason = self.unsupported_reason(binding,dtype)
        if reason:
            raise ContractUnavailable(reason)
        bench = copy.copy(self.benches[binding['variant']])
        bench.device = device
        case = self.cases(binding['variant'],dtype)[binding['case']]
        if bench.supports_cases():
            values = bench.build_inputs(case)
        else:
            shape, index = case
            bench.shapes = [shape]
            iterator = iter(bench.get_input_iter(dtype))
            values = next(itertools.islice(iterator,index,index+1))
        return bench, bench.unpack_to_args_kwargs(values)

    def build_inputs(self, binding, dtype, device):
        devices = []
        dev = torch.device(device)
        if dev.type == 'cuda':
            devices = [dev.index if dev.index is not None else torch.cuda.current_device()]
        if isinstance(devices,list) and torch.device(device).type not in {'cuda','cpu'}:
            raise ContractUnavailable('This baseline snapshot targets NVIDIA CUDA/CPU only')
        python_rng = random.getstate()
        try:
            random.seed(0)
            with torch.random.fork_rng(devices=devices):
                # Seed only the CPU generator and the selected CUDA device.
                torch.random.default_generator.manual_seed(0)
                if devices:
                    with torch.cuda.device(devices[0]):
                        torch.cuda.manual_seed(0)
                bench, (args, kwargs) = self._build(binding,dtype,device)
                self._input_descriptions[(binding['variant'],binding['case'],str(dtype))] = {'args':_describe(args),'kwargs':_describe(kwargs)}
                if bench.is_backward:
                    out = bench.torch_op(*args,**kwargs)
                    grad = torch.randn_like(out)
                    inputs = [x for x in args if torch.is_tensor(x) and x.requires_grad]
                    return (out,inputs,grad), {}
                if self.multiple_references:
                    kwargs = dict(kwargs, _baseline_variant=binding['variant'])
                return args, kwargs
        finally:
            random.setstate(python_rng)

    def config(self, binding, dtype):
        result = {'dims':binding['shape'], 'benchmark_variant':binding['variant'], 'benchmark_case':binding['case']}
        description = self._input_descriptions.get((binding['variant'],binding['case'],str(dtype)))
        if description is not None:
            result['inputs'] = description
        return result

    def key_shape(self, binding):
        return json.dumps({'shape':binding['shape'], 'variant':binding['variant'], 'case':binding['case']}, sort_keys=True,separators=(',',':'))


def install(namespace, name):
    contract = Contract(name,namespace)
    namespace.update(OP_NAME=name, DTYPES=[], IS_INPLACE=False,
                     NATIVE_UNAVAILABLE_REASON=contract.failure or None,
                     BASELINE_STATUS='UNSUPPORTED' if contract.failure else 'IMPLEMENTED_UNVERIFIED',
                     BENCHMARK_SOURCES=[v['source'] for v in contract.record['variants']])
    for method in ['native','grid','build_inputs','key_shape','unsupported_reason','config']:
        namespace[method] = getattr(contract,method)
    # Collectors inspect DTYPES before calling native(). Initialization never allocates inputs.
    contract.initialize()

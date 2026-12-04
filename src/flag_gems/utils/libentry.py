"""Registration decorators omitted from the PointwiseDynamic-only demo."""


def libentry(*args, **kwargs):
    def decorate(fn):
        fn.jit_function = fn
        return fn
    return decorate

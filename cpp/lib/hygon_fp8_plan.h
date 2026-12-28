// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>

namespace flag_gems::hygon_fp8::aot {

struct Projection {
  int n, k;
};
struct Tile {
  int f, bm, bn, sk;
};
struct Binding {
  const char* symbol;
  unsigned shared;
  int warps;
};
struct Interval {
  int projection, last, config, main, reduce;
};

// Generated from the built-in gfx938 selector and the compiled signatures.
#include "hygon_fp8_image.inc"

struct Launch {
  int id = -1, x = 0, y = 0, count = 0;
  int32_t values[6] {};
  void add(int v) {
    // LibTritonJIT folds specialized integer 1 out of the HIP ABI.
    if (v != 1) values[count++] = v;
  }
};
struct Plan {
  int split = 0;
  Launch main, reduce;
};
constexpr int kMaxM = 1024;
using Plans = std::array<std::array<Plan, kMaxM>, std::size(projections)>;

inline int projection_index(int64_t n, int64_t k) {
  for (int p = 0; p < int(std::size(projections)); ++p)
    if (projections[p].n == n && projections[p].k == k) return p;
  return -1;
}

inline void build_plans(Plans& plans) {
  int next[std::size(projections)] {};
  for (const auto& r : intervals) {
    if (r.projection < 0 || r.projection >= int(std::size(projections)) || r.config < 0 ||
        r.config >= int(std::size(cfg)) || r.main < 0 || r.main >= int(std::size(bindings)))
      throw std::logic_error("Invalid HCU FP8 AOT interval");
    const auto [n, k] = projections[r.projection];
    const auto& tile = cfg[r.config];
    int& i = next[r.projection];
    if (r.last <= i || r.last > kMaxM || tile.bm <= 0 || tile.bn <= 0 || tile.sk <= 0 ||
        (tile.sk > 1 && (r.reduce < 0 || r.reduce >= int(std::size(bindings)))))
      throw std::logic_error("Invalid HCU FP8 AOT launch plan");
    for (; i < r.last; ++i) {
      const int m = i + 1;
      const int x = (n + tile.bn - 1) / tile.bn, y = (m + tile.bm - 1) / tile.bm;
      auto& plan = plans[r.projection][i];
      plan.split = tile.sk;
      auto& main = plan.main;
      main.id = r.main;
      // _Algorithm IDs are shared with the HCU operator's tuning YAML.
      if (tile.f >= 4) {
        main.x = x;
        main.y = y;
        // Assembly retains its i32 M argument even for static templates and M=1.
        main.values[main.count++] = m;
        continue;
      }
      main.x = x * y * tile.sk;
      main.y = 1;
      if (tile.f == 2) continue;  // BUFFERED has no runtime scalar arguments.
      for (int v : {m, n, k, k, k}) main.add(v);
      if (tile.sk == 1) {
        main.add(n);
      } else {
        auto& reduce = plan.reduce;
        reduce.id = r.reduce;
        reduce.x = (m * n + 1023) / 1024;
        reduce.y = 1;
        for (int v : {m, n, n}) reduce.add(v);
      }
    }
  }
  for (int m : next)
    if (m != kMaxM) throw std::logic_error("Incomplete HCU FP8 AOT projection");
}

// Addresses belong to this call. Only precomputed scalar storage is shared.
template <class Submit>
inline void pack(const Launch& launch, std::initializer_list<const void*> pointers, Submit submit) {
  void* args[5 + 6 + 2];
  int i = 0;
  for (const auto& ptr : pointers) args[i++] = const_cast<void*>(static_cast<const void*>(&ptr));
  for (int j = 0; j < launch.count; ++j) args[i++] = const_cast<int32_t*>(&launch.values[j]);
  uintptr_t scratch = 0, profile = 0;
  args[i++] = &scratch;
  args[i++] = &profile;
  submit(args, i);
}

}  // namespace flag_gems::hygon_fp8::aot

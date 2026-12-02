// Copyright 2026 Pierre Talbot

#include <cassert>
#include <cstdio>
#include "battery/allocator.hpp"
#include "battery/unique_ptr.hpp"
#include "lala/logic/formula_arena.hpp"

using namespace lala;
using namespace battery;

using Arena = FormulaArena<managed_allocator>;
using T = Term<managed_allocator>;

/** The sum of the integer constants of `t` and the number of variable occurrences. */
__device__ void visit(const T& t, long long& sum, int& vars) {
  if(t.is(T::Z)) {
    sum += t.z();
  }
  else if(t.is(T::LV)) {
    ++vars;
  }
  else if(t.is(T::Seq)) {
    for(size_t i = 0; i < t.arity(); ++i) {
      visit(t.seq(i), sum, vars);
    }
  }
  else if(t.is(T::S)) {
    for(size_t i = 0; i < t.s().size(); ++i) {
      visit(battery::get<0>(t.s()[i]), sum, vars);
      visit(battery::get<1>(t.s()[i]), sum, vars);
    }
  }
}

__global__ void read_kernel(const Arena* arena, long long* sum, int* vars, int* binaries, long long* nested, int* comparisons) {
  *sum = 0;
  *vars = 0;
  *binaries = 0;
  *comparisons = 0;
  auto roots = arena->roots();
  for(size_t i = 0; i < roots.size(); ++i) {
    T t(*arena, roots[i]);
    *binaries += t.is_binary();
    visit(t, *sum, *vars);
    // The kind is read from the reference, and the built-in symbols are usable on the device.
    if(roots[i].kind() == TermKind::APP && (arena->op(roots[i]) == sig::ZLEQ || arena->op(roots[i]) == sig::ZGEQ)) {
      ++*comparisons;
    }
  }
  // `x = y + 5`: the second child of the second child.
  *nested = arena->int_value(arena->child(roots[2], 1, 1));
}

/** In-place edits on the device: replace every integer child of a root by its double. */
__global__ void edit_kernel(Arena* arena) {
  auto roots = arena->roots();
  for(size_t i = 0; i < roots.size(); ++i) {
    if(arena->is_app(roots[i])) {
      auto cs = arena->children_mut(roots[i]);
      for(size_t j = 0; j < cs.size(); ++j) {
        if(cs[j].is_small_int()) {
          cs[j] = Ref::small_int(2 * cs[j].small_int_value());
        }
      }
    }
  }
}

int main() {
  auto arena = make_unique<Arena, managed_allocator>();
  Ref x = Ref::var(SymID("gpu_x"));
  Ref y = Ref::var(SymID("gpu_y"));
  arena->push_root(arena->make_exists(SymID("gpu_x"), Sort<managed_allocator>(Sort<managed_allocator>::Int)));
  arena->push_root(arena->make(sig::ZLEQ, {x, arena->make_int(10)}));
  arena->push_root(arena->make(sig::ZEQ, {x, arena->make(sig::ZADD, {y, arena->make_int(5)})}));
  arena->push_root(arena->make(sig::IN, {y, arena->make_set({arena->make_int(1), arena->make_int(3)})}));
  arena->push_root(arena->make(sig::ZGEQ, {x, arena->make_int(1LL << 40)}));
  auto sum = make_unique<long long, managed_allocator>(0);
  auto vars = make_unique<int, managed_allocator>(0);
  auto binaries = make_unique<int, managed_allocator>(0);
  auto nested = make_unique<long long, managed_allocator>(0);
  auto comparisons = make_unique<int, managed_allocator>(0);
  read_kernel<<<1, 1>>>(arena.get(), sum.get(), vars.get(), binaries.get(), nested.get(), comparisons.get());
  CUDAEX(cudaDeviceSynchronize());
  long long expected = 10 + 5 + 1 + 3 + (1LL << 40);
  if(*sum != expected || *vars != 5 || *binaries != 4 || *nested != 5 || *comparisons != 2) {
    printf("sum = %lld (expected %lld), vars = %d (expected 5), binaries = %d (expected 4), nested = %lld (expected 5), comparisons = %d (expected 2)\n",
      *sum, expected, *vars, *binaries, *nested, *comparisons);
    assert(false);
    return 1;
  }
  edit_kernel<<<1, 1>>>(arena.get());
  CUDAEX(cudaDeviceSynchronize());
  if(arena->int_value(arena->child(arena->roots()[1], 1)) != 20) {
    printf("the edit on the device is not visible on the host\n");
    assert(false);
    return 1;
  }
  return 0;
}

// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_TESTS_BUILDERS_HPP
#define LALA_CORE_TESTS_BUILDERS_HPP

#include <initializer_list>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/formula_arena.hpp"

/** Small builders of formulas for the tests: they write in a single arena, `test_arena()`, which lives as long as the test program,
 * and return the `Term` of the new formula. The tests that check the content of an arena (its size, its roots) use their own arena. */

namespace lala::testing {

using Arena = FormulaArena<battery::standard_allocator>;
using T = Term<battery::standard_allocator>;
using S = Sort<battery::standard_allocator>;

inline Arena& test_arena() {
  static Arena arena;
  return arena;
}

inline T term(Ref r) { return T(test_arena(), r); }
inline T var(const char* name) { return term(Ref::var(SymID(name))); }
inline T var(SymID x) { return term(Ref::var(x)); }
inline T z(logic_int v) { return term(test_arena().make_int(v)); }
inline T boolean(bool b) { return term(Ref::boolean(b)); }
inline T real(double lb, double ub) { return term(test_arena().make_real(lb, ub)); }
inline T real(double r) { return real(r, r); }
inline T exists(const char* name, S::Tag tag) { return term(test_arena().make_exists(SymID(name), S(tag))); }
inline T exists(SymID x, const S& sort) { return term(test_arena().make_exists(x, sort)); }

/** The set of integers `{l..u}`. */
inline T set_z(logic_int l, logic_int u) {
  return term(test_arena().make_set({test_arena().make_int(l), test_arena().make_int(u)}));
}

inline T empty_set() { return term(test_arena().make_set(battery::span<const Ref>())); }

/** The set of the terms `bounds = {l1, u1, l2, u2, ...}`, i.e. `{l1..u1, l2..u2, ...}`. */
inline T set_of(std::initializer_list<T> bounds) {
  std::vector<Ref> refs;
  for(const T& b : bounds) {
    refs.push_back(b.ref());
  }
  return term(test_arena().make_set(battery::span<const Ref>(refs.data(), refs.size())));
}

/** `op(cs...)`, with the children of the same associative built-in symbol merged if `flatten`. */
inline T app(SymID op, std::initializer_list<T> cs, bool flatten = true) {
  std::vector<Ref> refs;
  for(const T& c : cs) {
    refs.push_back(c.ref());
  }
  return term(test_arena().make(op, battery::span<const Ref>(refs.data(), refs.size()), flatten));
}

/** An application of the extended symbol `name` (never flattened). */
inline T app(const char* name, std::initializer_list<T> cs) {
  return app(SymID(name), cs, false);
}

inline T unary(SymID sig, const T& x) { return app(sig, {x}); }
inline T binary(const T& l, SymID sig, const T& r, bool flatten = true) { return app(sig, {l, r}, flatten); }

/** Structural equality of two terms, possibly of different arenas (`==` on references is identity). */
template <class A1, class A2>
bool same_term(const Term<A1>& a, const Term<A2>& b) { return a.arena().equal(a.ref(), b.arena(), b.ref()); }

/** The conjunction of the terms of `cs`. */
inline T conj(const std::vector<T>& cs) {
  std::vector<Ref> refs;
  for(const T& c : cs) {
    refs.push_back(c.ref());
  }
  return term(test_arena().make(sig::AND, battery::span<const Ref>(refs.data(), refs.size())));
}

/** Set the roots of `arena` to the conjuncts of `f` (a term of any arena). */
inline void set_roots(Arena& arena, const T& f) {
  arena.clear_roots();
  arena.push_root(copy_into(f, arena));
}

/** The conjunction of the roots of `arena` (`true` if there is none, the root itself if there is one), as a term of `test_arena()`. */
inline T conjunction_of(const Arena& arena) {
  if(arena.roots().empty()) {
    return boolean(true);
  }
  std::vector<Ref> refs;
  for(Ref r : arena.roots()) {
    refs.push_back(test_arena().copy_from(arena, r));
  }
  if(refs.size() == 1) {
    return term(refs[0]);
  }
  return term(test_arena().make(sig::AND, battery::span<const Ref>(refs.data(), refs.size()), false));
}

} // namespace lala::testing

#endif

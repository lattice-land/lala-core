// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_TESTS_BUILDERS_HPP
#define LALA_CORE_TESTS_BUILDERS_HPP

#include <initializer_list>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/formula_arena.hpp"

/** Small builders of formulas for the tests: they write in a single arena, `test_arena()` (also named `ta`), which lives as long as the test program,
 * and return the reference to the new term. The tests that check the content of an arena (its size, its roots) use their own arena. */

namespace lala::testing {

using Arena = FormulaArena<battery::standard_allocator>;
using T = Ref;
using S = Sort<battery::standard_allocator>;

inline Arena& test_arena() {
  static Arena arena;
  return arena;
}

/** The arena of the terms built by the builders below. */
inline Arena& ta = test_arena();

inline T var(const char* name) { return Ref::var(SymID(name)); }
inline T var(SymID x) { return Ref::var(x); }
inline T z(logic_int v) { return ta.make_int(v); }
inline T boolean(bool b) { return Ref::boolean(b); }
inline T real(double lb, double ub) { return ta.make_real(lb, ub); }
inline T real(double r) { return real(r, r); }
inline T exists(const char* name, S::Tag tag) { return ta.make_exists(SymID(name), S(tag)); }
inline T exists(SymID x, const S& sort) { return ta.make_exists(x, sort); }

/** The set of integers `{l..u}`. */
inline T set_z(logic_int l, logic_int u) {
  return ta.make_set({ta.make_int(l), ta.make_int(u)});
}

inline T empty_set() { return ta.make_set(battery::span<const Ref>()); }

/** The set of the terms `bounds = {l1, u1, l2, u2, ...}`, i.e. `{l1..u1, l2..u2, ...}`. */
inline T set_of(std::initializer_list<T> bounds) {
  return ta.make_set(battery::span<const Ref>(bounds.begin(), bounds.size()));
}

/** `op(cs...)`, with the children of the same associative built-in symbol merged if `flatten`. */
inline T app(SymID op, std::initializer_list<T> cs, bool flatten = true) {
  return ta.make(op, battery::span<const Ref>(cs.begin(), cs.size()), flatten);
}

/** An application of the extended symbol `name` (never flattened). */
inline T app(const char* name, std::initializer_list<T> cs) {
  return app(SymID(name), cs, false);
}

inline T unary(SymID sig, T x) { return app(sig, {x}); }
inline T binary(T l, SymID sig, T r, bool flatten = true) { return app(sig, {l, r}, flatten); }

/** Structural equality of two terms of `test_arena()` (`==` on references is identity). */
inline bool same_term(T a, T b) { return ta.equal(a, b); }

/** The conjunction of the terms of `cs`. */
inline T conj(const std::vector<T>& cs) {
  return ta.make(sig::AND, battery::span<const Ref>(cs.data(), cs.size()));
}

/** Set the roots of `arena` to the conjuncts of `f`, a term of `test_arena()`. */
inline void set_roots(Arena& arena, T f) {
  arena.clear_roots();
  arena.push_root(arena.copy_from(ta, f));
}

} // namespace lala::testing

#endif

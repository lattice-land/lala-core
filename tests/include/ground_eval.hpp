// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_TESTS_GROUND_EVAL_HPP
#define LALA_CORE_TESTS_GROUND_EVAL_HPP

#include <optional>
#include <random>
#include <unordered_map>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ast.hpp"
#include "builders.hpp"

/** Test helpers to check that a transformation preserves the meaning of a formula:
 *  - `ground_eval` computes the value of a formula under an assignment of its variables;
 *  - `RandomFormulas` generates well-sorted formulas over the integer variables `x, y, z` and the Boolean variables `a, b`;
 *  - `same_meaning` compares two formulas on every assignment of small domains. */

namespace lala::testing {

using Assignment = std::unordered_map<SymID, logic_int>;

/** The value of `t` under `a` (Booleans are 0 and 1, a formula holds when its value is not 0), or `{}` if it is undefined (e.g., a division by zero) or not supported.
 * An existential quantifier holds; the variables it declares are given by `a`. */
template <class Alloc>
std::optional<logic_int> ground_eval(const FormulaArena<Alloc>& arena, Term t, const Assignment& a) {
  switch(t.kind()) {
    case TermKind::BOOL: return t.boolean() ? 1 : 0;
    case TermKind::INT: case TermKind::BIG_INT: return arena.int_value(t);
    case TermKind::VAR: {
      auto it = a.find(t.var());
      if(it == a.end()) { return {}; }
      return it->second;
    }
    case TermKind::EXISTS: return 1;
    case TermKind::APP: break;
    default: return {};
  }
  SymID sig = arena.op(t);
  size_t n = arena.arity(t);
  // A symbol applied to a wrong number of arguments has no value.
  switch(sig) {
    case sig::AND: case sig::OR: case sig::ZADD: case sig::ZMUL: break;
    case sig::NOT: case sig::ZNEG: case sig::ZABS: case sig::BOOL2INT: case sig::INT2BOOL: if(n != 1) { return {}; } break;
    case sig::ITE: if(n != 3) { return {}; } break;
    default: if(n != 2) { return {}; } break;
  }
  auto arg = [&](size_t i) { return ground_eval(arena, arena.child(t, i), a); };
  // Short-circuit free evaluation of all arguments, except for the set of `sig::IN`.
  std::vector<logic_int> v;
  if(sig != sig::IN) {
    for(size_t i = 0; i < n; ++i) {
      auto x = arg(i);
      if(!x.has_value()) { return {}; }
      v.push_back(*x);
    }
  }
  auto b = [](bool x) -> std::optional<logic_int> { return x ? 1 : 0; };
  switch(sig) {
    case sig::AND: { for(auto x : v) { if(x == 0) return 0; } return 1; }
    case sig::OR: { for(auto x : v) { if(x != 0) return 1; } return 0; }
    case sig::NOT: return b(v[0] == 0);
    case sig::IMPLY: return b(v[0] == 0 || v[1] != 0);
    case sig::EQUIV: return b((v[0] != 0) == (v[1] != 0));
    case sig::XOR: return b((v[0] != 0) != (v[1] != 0));
    case sig::ITE: return v[0] != 0 ? v[1] : v[2];
    case sig::ZEQ: return b(v[0] == v[1]);
    case sig::ZNEQ: return b(v[0] != v[1]);
    case sig::ZLEQ: return b(v[0] <= v[1]);
    case sig::ZLT: return b(v[0] < v[1]);
    case sig::ZGEQ: return b(v[0] >= v[1]);
    case sig::ZGT: return b(v[0] > v[1]);
    case sig::ZADD: { logic_int s = 0; for(auto x : v) { s += x; } return s; }
    case sig::ZMUL: { logic_int p = 1; for(auto x : v) { p *= x; } return p; }
    case sig::ZSUB: return v[0] - v[1];
    case sig::ZNEG: return -v[0];
    case sig::ZABS: return v[0] < 0 ? -v[0] : v[0];
    case sig::ZMIN: return v[0] < v[1] ? v[0] : v[1];
    case sig::ZMAX: return v[0] > v[1] ? v[0] : v[1];
    case sig::ZTDIV: if(v[1] == 0) return {}; return battery::tdiv(v[0], v[1]);
    case sig::ZFDIV: if(v[1] == 0) return {}; return battery::fdiv(v[0], v[1]);
    case sig::ZCDIV: if(v[1] == 0) return {}; return battery::cdiv(v[0], v[1]);
    case sig::ZEDIV: if(v[1] == 0) return {}; return battery::ediv(v[0], v[1]);
    case sig::ZTMOD: if(v[1] == 0) return {}; return battery::tmod(v[0], v[1]);
    case sig::ZFMOD: if(v[1] == 0) return {}; return battery::fmod(v[0], v[1]);
    case sig::ZCMOD: if(v[1] == 0) return {}; return battery::cmod(v[0], v[1]);
    case sig::ZEMOD: if(v[1] == 0) return {}; return battery::emod(v[0], v[1]);
    case sig::ZPOW: if(v[1] < 0) return {}; return battery::ipow(v[0], v[1]);
    case sig::BOOL2INT: return b(v[0] != 0);
    case sig::INT2BOOL: return b(v[0] != 0);
    case sig::IN: {
      auto x = arg(0);
      if(!x.has_value() || !arena.is_set(arena.child(t, 1))) { return {}; }
      auto set = arena.set_intervals(arena.child(t, 1));
      for(size_t i = 0; i < set.size(); ++i) {
        auto l = ground_eval(arena, battery::get<0>(set[i]), a);
        auto u = ground_eval(arena, battery::get<1>(set[i]), a);
        if(!l.has_value() || !u.has_value()) { return {}; }
        if(*x >= *l && *x <= *u) { return 1; }
      }
      return 0;
    }
    default: return {};
  }
}

/** Every assignment of `x, y, z` in [-2, 2] and `a, b` in {0, 1}. */
inline std::vector<Assignment> small_assignments() {
  std::vector<Assignment> res;
  for(int x = -2; x <= 2; ++x) {
    for(int y = -2; y <= 2; ++y) {
      for(int z = -2; z <= 2; ++z) {
        for(int a = 0; a <= 1; ++a) {
          for(int b = 0; b <= 1; ++b) {
            res.push_back({{SymID("x"), x}, {SymID("y"), y}, {SymID("z"), z}, {SymID("a"), a}, {SymID("b"), b}});
          }
        }
      }
    }
  }
  return res;
}

/** `term` and `g` (terms of `arena`) have the same value (as formulas: zero or not) on every assignment where `term` is defined. */
template <class Alloc>
bool same_meaning(const FormulaArena<Alloc>& arena, Term term, Term g, const std::vector<Assignment>& assignments, bool as_formula = true) {
  for(const auto& a : assignments) {
    auto vf = ground_eval(arena, term, a);
    if(!vf.has_value()) { continue; }
    auto vg = ground_eval(arena, g, a);
    if(!vg.has_value()) { return false; }
    if(as_formula ? ((*vf != 0) != (*vg != 0)) : (*vf != *vg)) { return false; }
  }
  return true;
}

/** Random well-sorted formulas over `x, y, z: int` and `a, b: bool`, built in `test_arena()`. */
class RandomFormulas {
  std::mt19937 rng;
  bool with_ite;

  int pick(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); }
  T ivar() { const char* names[] = {"x", "y", "z"}; return var(names[pick(3)]); }
  T bvar() { return var(pick(2) ? "a" : "b"); }
  T k() { return z(pick(7) - 3); }

  T nary(SymID sig, bool is_int, int depth) {
    std::vector<Term> cs;
    int n = 2 + pick(2);
    for(int i = 0; i < n; ++i) {
      cs.push_back(is_int ? int_term(depth - 1) : bool_term(depth - 1));
    }
    return ta.make(sig, battery::span<const Term>(cs.data(), cs.size()));
  }

public:
  /** `with_ite`: generate `sig::ITE` terms (not supported by the ternarization). */
  RandomFormulas(unsigned seed, bool with_ite = true): rng(seed), with_ite(with_ite) {}

  T int_term(int depth) {
    if(depth <= 0 || pick(4) == 0) {
      return pick(2) ? ivar() : k();
    }
    switch(pick(12)) {
      case 0: return nary(sig::ZADD, true, depth);
      case 1: return nary(sig::ZMUL, true, depth);
      case 2: { T l = int_term(depth - 1); T r = int_term(depth - 1); return binary(l, sig::ZSUB, r); }
      case 3: return unary(sig::ZNEG, int_term(depth - 1));
      case 4: return unary(sig::ZABS, int_term(depth - 1));
      case 5: { T l = int_term(depth - 1); SymID s = pick(2) ? sig::ZMIN : sig::ZMAX; T r = int_term(depth - 1); return binary(l, s, r); }
      case 6: { SymID divs[] = {sig::ZTDIV, sig::ZFDIV, sig::ZCDIV, sig::ZEDIV}; T l = int_term(depth - 1); SymID s = divs[pick(4)]; T r = int_term(depth - 1); return binary(l, s, r); }
      case 7: { SymID mods[] = {sig::ZTMOD, sig::ZFMOD, sig::ZCMOD, sig::ZEMOD}; T l = int_term(depth - 1); SymID s = mods[pick(4)]; T r = int_term(depth - 1); return binary(l, s, r); }
      case 8: return unary(sig::BOOL2INT, bool_term(depth - 1));
      case 9: if(with_ite) { T c = bool_term(depth - 1); T t = int_term(depth - 1); T e = int_term(depth - 1); return app(sig::ITE, {c, t, e}); } return int_term(depth - 1);
      case 10: { T l = int_term(depth - 1); return binary(l, sig::ZPOW, z(pick(3))); }
      default: { T x = ivar(); return binary(x, sig::ZADD, k()); }
    }
  }

  T bool_term(int depth) {
    if(depth <= 0 || pick(5) == 0) {
      return pick(3) ? bvar() : boolean(pick(2));
    }
    switch(pick(12)) {
      case 0: { SymID cmps[] = {sig::ZEQ, sig::ZNEQ, sig::ZLEQ, sig::ZLT, sig::ZGT, sig::ZGEQ}; T l = int_term(depth - 1); SymID s = cmps[pick(6)]; T r = int_term(depth - 1); return binary(l, s, r); }
      case 1: { SymID cmps[] = {sig::ZEQ, sig::ZNEQ, sig::ZLEQ, sig::ZLT, sig::ZGT, sig::ZGEQ}; T l = k(); SymID s = cmps[pick(6)]; T r = ivar(); return binary(l, s, r); }
      case 2: return nary(sig::AND, false, depth);
      case 3: return nary(sig::OR, false, depth);
      case 4: return unary(sig::NOT, bool_term(depth - 1));
      case 5: { T l = bool_term(depth - 1); T r = bool_term(depth - 1); return binary(l, sig::IMPLY, r); }
      case 6: { T l = bool_term(depth - 1); T r = bool_term(depth - 1); return binary(l, sig::EQUIV, r); }
      case 7: { T l = bool_term(depth - 1); T r = bool_term(depth - 1); return binary(l, sig::XOR, r); }
      case 8: return unary(sig::INT2BOOL, int_term(depth - 1));
      case 9: {
        T e = int_term(depth - 1);
        int l = pick(5) - 2;
        std::vector<Term> bounds = {ta.make_int(l), ta.make_int(l + pick(2))};
        if(pick(2)) {
          bounds.push_back(ta.make_int(l + 2));
          bounds.push_back(ta.make_int(l + 3));
        }
        T set = ta.make_set(battery::span<const Term>(bounds.data(), bounds.size()));
        return binary(e, sig::IN, set);
      }
      case 10: { T x = ivar(); T y = ivar(); SymID s = pick(2) ? sig::ZEQ : sig::ZNEQ; return binary(binary(x, sig::ZADD, unary(sig::ZNEG, y)), s, z(0)); }
      default: { T x = ivar(); T k1 = k(); T k2 = k(); return binary(binary(x, sig::ZADD, k1), sig::ZNEQ, k2); }
    }
  }
};

} // namespace lala::testing

#endif

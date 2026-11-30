// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_TESTS_GROUND_EVAL_HPP
#define LALA_CORE_TESTS_GROUND_EVAL_HPP

#include <optional>
#include <random>
#include <unordered_map>
#include <vector>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/formula_arena.hpp"

/** Test helpers to check that a transformation preserves the meaning of a formula:
 *  - `ground_eval` computes the value of a formula under an assignment of its variables;
 *  - `RandomFormulas` generates well-sorted formulas over the integer variables `x, y, z` and the Boolean variables `a, b`;
 *  - `same_meaning` compares two formulas on every assignment of small domains. */

namespace lala::testing {

using Assignment = std::unordered_map<SymID, logic_int>;

/** The value of `t` under `a` (Booleans are 0 and 1, a formula holds when its value is not 0), or `{}` if it is undefined (e.g., a division by zero) or not supported.
 * An existential quantifier holds; the variables it declares are given by `a`. */
template <class Alloc>
std::optional<logic_int> ground_eval(const Term<Alloc>& t, const Assignment& a) {
  using T = Term<Alloc>;
  switch(t.index()) {
    case T::B: return t.b() ? 1 : 0;
    case T::Z: return t.z();
    case T::LV: {
      auto it = a.find(t.lv());
      if(it == a.end()) { return {}; }
      return it->second;
    }
    case T::E: return 1;
    case T::Seq: break;
    default: return {};
  }
  Sig sig = t.sig();
  size_t n = t.arity();
  // A symbol applied to a wrong number of arguments has no value.
  switch(sig) {
    case AND: case OR: case ZADD: case ZMUL: break;
    case NOT: case ZNEG: case ZABS: case BOOL2INT: case INT2BOOL: if(n != 1) { return {}; } break;
    case ITE: if(n != 3) { return {}; } break;
    default: if(n != 2) { return {}; } break;
  }
  auto arg = [&](size_t i) { return ground_eval(t.seq(i), a); };
  // Short-circuit free evaluation of all arguments, except for the set of `IN`.
  std::vector<logic_int> v;
  if(sig != IN) {
    for(size_t i = 0; i < n; ++i) {
      auto x = arg(i);
      if(!x.has_value()) { return {}; }
      v.push_back(*x);
    }
  }
  auto b = [](bool x) -> std::optional<logic_int> { return x ? 1 : 0; };
  switch(sig) {
    case AND: { for(auto x : v) { if(x == 0) return 0; } return 1; }
    case OR: { for(auto x : v) { if(x != 0) return 1; } return 0; }
    case NOT: return b(v[0] == 0);
    case IMPLY: return b(v[0] == 0 || v[1] != 0);
    case EQUIV: return b((v[0] != 0) == (v[1] != 0));
    case XOR: return b((v[0] != 0) != (v[1] != 0));
    case ITE: return v[0] != 0 ? v[1] : v[2];
    case ZEQ: return b(v[0] == v[1]);
    case ZNEQ: return b(v[0] != v[1]);
    case ZLEQ: return b(v[0] <= v[1]);
    case ZLT: return b(v[0] < v[1]);
    case ZGEQ: return b(v[0] >= v[1]);
    case ZGT: return b(v[0] > v[1]);
    case ZADD: { logic_int s = 0; for(auto x : v) { s += x; } return s; }
    case ZMUL: { logic_int p = 1; for(auto x : v) { p *= x; } return p; }
    case ZSUB: return v[0] - v[1];
    case ZNEG: return -v[0];
    case ZABS: return v[0] < 0 ? -v[0] : v[0];
    case ZMIN: return v[0] < v[1] ? v[0] : v[1];
    case ZMAX: return v[0] > v[1] ? v[0] : v[1];
    case ZTDIV: if(v[1] == 0) return {}; return battery::tdiv(v[0], v[1]);
    case ZFDIV: if(v[1] == 0) return {}; return battery::fdiv(v[0], v[1]);
    case ZCDIV: if(v[1] == 0) return {}; return battery::cdiv(v[0], v[1]);
    case ZEDIV: if(v[1] == 0) return {}; return battery::ediv(v[0], v[1]);
    case ZTMOD: if(v[1] == 0) return {}; return battery::tmod(v[0], v[1]);
    case ZFMOD: if(v[1] == 0) return {}; return battery::fmod(v[0], v[1]);
    case ZCMOD: if(v[1] == 0) return {}; return battery::cmod(v[0], v[1]);
    case ZEMOD: if(v[1] == 0) return {}; return battery::emod(v[0], v[1]);
    case ZPOW: if(v[1] < 0) return {}; return battery::ipow(v[0], v[1]);
    case BOOL2INT: return b(v[0] != 0);
    case INT2BOOL: return b(v[0] != 0);
    case IN: {
      auto x = arg(0);
      if(!x.has_value() || !t.seq(1).is(T::S)) { return {}; }
      auto set = t.seq(1).s();
      for(size_t i = 0; i < set.size(); ++i) {
        auto l = ground_eval(battery::get<0>(set[i]), a);
        auto u = ground_eval(battery::get<1>(set[i]), a);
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

/** `f` and `g` have the same value (as formulas: zero or not) on every assignment where `f` is defined. */
template <class Alloc>
bool same_meaning(const Term<Alloc>& f, const Term<Alloc>& g, const std::vector<Assignment>& assignments, bool as_formula = true) {
  for(const auto& a : assignments) {
    auto vf = ground_eval(f, a);
    if(!vf.has_value()) { continue; }
    auto vg = ground_eval(g, a);
    if(!vg.has_value()) { return false; }
    if(as_formula ? ((*vf != 0) != (*vg != 0)) : (*vf != *vg)) { return false; }
  }
  return true;
}

/** Random well-sorted formulas over `x, y, z: int` and `a, b: bool`, as `TFormula` (to compare with the `TFormula` algorithms) to be converted into an arena. */
class RandomFormulas {
  using F = TFormula<battery::standard_allocator>;
  std::mt19937 rng;
  bool with_ite;

  int pick(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); }
  F ivar() { const char* names[] = {"x", "y", "z"}; return F::make_lvar(SymID(names[pick(3)])); }
  F bvar() { return F::make_lvar(SymID(pick(2) ? "a" : "b")); }
  F k() { return F::make_z(pick(7) - 3); }

  F nary(Sig sig, bool is_int, int depth) {
    F::Sequence seq;
    int n = 2 + pick(2);
    for(int i = 0; i < n; ++i) {
      seq.push_back(is_int ? int_term(depth - 1) : bool_term(depth - 1));
    }
    return F::make_nary(sig, std::move(seq));
  }

public:
  /** `with_ite`: generate `ITE` terms (not supported by the ternarization). */
  RandomFormulas(unsigned seed, bool with_ite = true): rng(seed), with_ite(with_ite) {}

  F int_term(int depth) {
    if(depth <= 0 || pick(4) == 0) {
      return pick(2) ? ivar() : k();
    }
    switch(pick(12)) {
      case 0: return nary(ZADD, true, depth);
      case 1: return nary(ZMUL, true, depth);
      case 2: return F::make_binary(int_term(depth - 1), ZSUB, int_term(depth - 1));
      case 3: return F::make_unary(ZNEG, int_term(depth - 1));
      case 4: return F::make_unary(ZABS, int_term(depth - 1));
      case 5: return F::make_binary(int_term(depth - 1), pick(2) ? ZMIN : ZMAX, int_term(depth - 1));
      case 6: { Sig divs[] = {ZTDIV, ZFDIV, ZCDIV, ZEDIV}; return F::make_binary(int_term(depth - 1), divs[pick(4)], int_term(depth - 1)); }
      case 7: { Sig mods[] = {ZTMOD, ZFMOD, ZCMOD, ZEMOD}; return F::make_binary(int_term(depth - 1), mods[pick(4)], int_term(depth - 1)); }
      case 8: return F::make_unary(BOOL2INT, bool_term(depth - 1));
      case 9: if(with_ite) { return F::make_nary(ITE, F::Sequence({bool_term(depth - 1), int_term(depth - 1), int_term(depth - 1)})); } return int_term(depth - 1);
      case 10: return F::make_binary(int_term(depth - 1), ZPOW, F::make_z(pick(3)));
      default: return F::make_binary(ivar(), ZADD, k());
    }
  }

  F bool_term(int depth) {
    if(depth <= 0 || pick(5) == 0) {
      return pick(3) ? bvar() : F::make_bool(pick(2));
    }
    switch(pick(12)) {
      case 0: { Sig cmps[] = {ZEQ, ZNEQ, ZLEQ, ZLT, ZGT, ZGEQ}; return F::make_binary(int_term(depth - 1), cmps[pick(6)], int_term(depth - 1)); }
      case 1: { Sig cmps[] = {ZEQ, ZNEQ, ZLEQ, ZLT, ZGT, ZGEQ}; return F::make_binary(k(), cmps[pick(6)], ivar()); }
      case 2: return nary(AND, false, depth);
      case 3: return nary(OR, false, depth);
      case 4: return F::make_unary(NOT, bool_term(depth - 1));
      case 5: return F::make_binary(bool_term(depth - 1), IMPLY, bool_term(depth - 1));
      case 6: return F::make_binary(bool_term(depth - 1), EQUIV, bool_term(depth - 1));
      case 7: return F::make_binary(bool_term(depth - 1), XOR, bool_term(depth - 1));
      case 8: return F::make_unary(INT2BOOL, int_term(depth - 1));
      case 9: {
        logic_set<F> set;
        int l = pick(5) - 2;
        set.push_back(battery::make_tuple(F::make_z(l), F::make_z(l + pick(2))));
        if(pick(2)) { set.push_back(battery::make_tuple(F::make_z(l + 2), F::make_z(l + 3))); }
        return F::make_binary(int_term(depth - 1), IN, F::make_set(std::move(set)));
      }
      case 10: return F::make_binary(F::make_binary(ivar(), ZADD, F::make_unary(ZNEG, ivar())), pick(2) ? ZEQ : ZNEQ, F::make_z(0));
      default: return F::make_binary(F::make_binary(ivar(), ZADD, k()), ZNEQ, k());
    }
  }
};

} // namespace lala::testing

#endif

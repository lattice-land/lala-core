// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <set>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;
using S = Sort<standard_allocator>;

namespace {
  F var(const char* name) { return F::make_lvar(SymID(name)); }
  F var(SymID x) { return F::make_lvar(x); }
  F exists(const char* name, S::Tag tag) { return F::make_exists(SymID(name), S(tag)); }
  F exists(SymID x, S::Tag tag) { return F::make_exists(x, S(tag)); }

  /** The symbols of the existential quantifiers of the conjunction `t`. */
  std::vector<SymID> declared(const F& t) {
    std::vector<SymID> res;
    for(int i = 0; i < t.seq().size(); ++i) {
      if(t.seq(i).is(F::E)) {
        res.push_back(battery::get<0>(t.seq(i).exists()));
      }
    }
    return res;
  }
}

/** The temporary variables introduced by the ternarization are anonymous: the only named symbols it creates are the constants `__CONSTANT_k`. */
TEST(Ternarize, TemporariesAreAnonymous) {
  // x = y + z * w + 5
  F::Sequence seq;
  for(const char* name : {"tz_x", "tz_y", "tz_z", "tz_w"}) {
    seq.push_back(exists(name, S::Int));
  }
  seq.push_back(F::make_binary(var("tz_x"), ZEQ,
    F::make_nary(ZADD, F::Sequence({var("tz_y"), F::make_binary(var("tz_z"), ZMUL, var("tz_w")), F::make_z(5)}))));
  F f = F::make_nary(AND, std::move(seq));
  size_t first_new_id = SymbolTable::instance().size();
  F t = ternarize(f);
  size_t end_id = SymbolTable::instance().size();
  ASSERT_GT(end_id, first_new_id);
  for(size_t id = first_new_id; id < end_id; ++id) {
    SymID s = SymID::from_id(static_cast<int>(id));
    if(s.is_named()) {
      EXPECT_TRUE(s.str().starts_with("__CONSTANT_")) << s.str();
    }
  }
  int anonymous = 0;
  for(SymID x : declared(t)) {
    anonymous += !x.is_named();
  }
  EXPECT_GE(anonymous, 2); // At least `z * w` and one partial sum.
  for(int i = 0; i < t.seq().size(); ++i) {
    EXPECT_TRUE((lala::impl::Ternarizer<F, VarEnv<standard_allocator>>::is_extended_ternary_form(t.seq(i))));
  }
}

TEST(Ternarize, ConstantVariables) {
  EXPECT_TRUE(is_constant_var(var("__CONSTANT_2")));
  EXPECT_EQ(value_of_constant(var("__CONSTANT_2")), 2);
  EXPECT_EQ(value_of_constant(var("__CONSTANT_m3")), -3);
  EXPECT_FALSE(is_constant_var(var("x")));
  EXPECT_FALSE(is_constant_var(var(SymID::fresh())));
  EXPECT_FALSE(is_constant_var(F::make_z(2)));
}

/** Ternarizing a formula that already contains anonymous temporaries (e.g. a formula ternarized before) introduces new, distinct ones. */
TEST(Ternarize, NoClashWithExistingTemporaries) {
  SymID t0 = SymID::fresh();
  F::Sequence seq;
  seq.push_back(exists(t0, S::Int));
  seq.push_back(exists("nc_x", S::Int));
  seq.push_back(exists("nc_y", S::Int));
  // t0 = x * y * (x + y)
  seq.push_back(F::make_binary(var(t0), ZEQ,
    F::make_nary(ZMUL, F::Sequence({var("nc_x"), var("nc_y"), F::make_binary(var("nc_x"), ZADD, var("nc_y"))}))));
  F t = ternarize(F::make_nary(AND, std::move(seq)));
  auto vars = declared(t);
  std::set<int> ids;
  for(SymID x : vars) {
    EXPECT_TRUE(ids.insert(x.id()).second) << "variable declared twice: " << x.to_string();
  }
  EXPECT_GT(vars.size(), 3);
  // Ternarizing again keeps the formula (it is already in ternary form) and declares no variable twice.
  F t2 = ternarize(t);
  std::set<int> ids2;
  for(SymID x : declared(t2)) {
    EXPECT_TRUE(ids2.insert(x.id()).second) << "variable declared twice: " << x.to_string();
  }
  EXPECT_EQ(ids, ids2);
}

/* --- Ternarization on a FormulaArena --- */

#include "lala/logic/formula_arena.hpp"
#include "ground_eval.hpp"

namespace {
  using Arena = FormulaArena<standard_allocator>;
  using T = Term<standard_allocator>;
  using namespace lala::testing;

  /** Name the anonymous temporaries `__VAR_Z_<i>`/`__VAR_B_<i>` in their order of declaration, to compare two ternary forms. */
  F name_temporaries(const F& t) {
    std::unordered_map<SymID, SymID> names;
    int zi = 0, bi = 0;
    auto visit = [&](const F& g) {
      if(g.is(F::E)) {
        const auto& [x, sort] = g.exists();
        if(!x.is_named()) {
          names[x] = SymID(sort.is_bool() ? "__VAR_B_" + std::to_string(bi++) : "__VAR_Z_" + std::to_string(zi++));
        }
      }
    };
    if(t.is(F::Seq) && t.sig() == AND) {
      for(int i = 0; i < t.seq().size(); ++i) { visit(t.seq(i)); }
    }
    else {
      visit(t);
    }
    F res = t;
    res.inplace_map([&](F& leaf, const F&) {
      if(leaf.is(F::LV) && names.contains(leaf.lv())) {
        leaf = F::make_lvar(names[leaf.lv()]);
      }
      else if(leaf.is(F::E) && names.contains(battery::get<0>(leaf.exists()))) {
        leaf = F::make_exists(names[battery::get<0>(leaf.exists())], battery::get<1>(leaf.exists()));
      }
    });
    return res;
  }

  /** var x, y, z: int; var a, b: bool; and `f`. */
  F with_decls(F f) {
    F::Sequence seq;
    for(const char* n : {"x", "y", "z"}) { seq.push_back(exists(n, S::Int)); }
    for(const char* n : {"a", "b"}) { seq.push_back(exists(n, S::Bool)); }
    seq.push_back(std::move(f));
    return F::make_nary(AND, std::move(seq));
  }

  /** Does the ternary form held by `a` hold under `sigma`?
   * The temporaries are computed from their defining constraints `t = (y op z)` (and `y = t + z` for a subtraction);
   * the Boolean temporaries defined only implicitly (e.g., by `t' = (t = 0)`) are searched exhaustively.
   * Returns `{}` when an integer temporary cannot be determined, or a value is undefined. */
  std::optional<bool> ternary_form_holds(const Arena& a, const Assignment& sigma) {
    Assignment env = sigma;
    std::vector<SymID> temporaries;
    auto roots = a.roots();
    for(size_t i = 0; i < roots.size(); ++i) {
      if(a.is_exists(roots[i])) {
        SymID x = a.exists_var(roots[i]);
        if(is_constant_var(F::make_lvar(x))) {
          env[x] = value_of_constant(F::make_lvar(x));
        }
        else if(!env.contains(x)) {
          temporaries.push_back(x);
        }
      }
    }
    for(bool changed = true; changed; ) {
      changed = false;
      for(size_t i = 0; i < roots.size(); ++i) {
        Ref r = roots[i];
        if(!a.is_app_of(r, ZEQ) || a.arity(r) != 2) { continue; }
        Ref lhs = a.child(r, 0);
        Ref rhs = a.child(r, 1);
        if(lhs.is_var() && !env.contains(lhs.var())) {
          auto v = ground_eval(T(a, rhs), env);
          if(v.has_value()) { env[lhs.var()] = *v; changed = true; }
        }
        else if(lhs.is_var() && a.is_app_of(rhs, ZADD) && a.arity(rhs) == 2 && a.child(rhs, 0).is_var() && !env.contains(a.child(rhs, 0).var())) {
          auto z = ground_eval(T(a, a.child(rhs, 1)), env);
          if(z.has_value()) { env[a.child(rhs, 0).var()] = env[lhs.var()] - *z; changed = true; }
        }
      }
    }
    std::vector<SymID> unknown;
    for(SymID t : temporaries) {
      if(!env.contains(t)) {
        bool is_bool = false;
        for(size_t i = 0; i < roots.size(); ++i) {
          if(a.is_exists(roots[i]) && a.exists_var(roots[i]) == t) { is_bool = a.exists_sort(roots[i]).is_bool(); }
        }
        if(!is_bool) { return {}; }
        unknown.push_back(t);
      }
    }
    if(unknown.size() > 8) { return {}; }
    for(int bits = 0; bits < (1 << unknown.size()); ++bits) {
      for(size_t j = 0; j < unknown.size(); ++j) { env[unknown[j]] = (bits >> j) & 1; }
      bool all = true;
      for(size_t i = 0; i < roots.size() && all; ++i) {
        auto v = ground_eval(T(a, roots[i]), env);
        if(!v.has_value()) { return {}; }
        all = *v != 0;
      }
      if(all) { return true; }
    }
    return false;
  }
}

/** The arena ternarization gives the same ternary form as the `TFormula` one (up to the names of the temporaries). */
TEST(ArenaTernarize, SameAsTFormula) {
  RandomFormulas gen(11);
  for(int i = 0; i < 500; ++i) {
    F f = with_decls(gen.bool_term(3));
    F expected = name_temporaries(ternarize(f, VarEnv<standard_allocator>(), {0, 1, 2}));
    Arena a;
    roots_from_tformula(f, a);
    ternarize(a, VarEnv<standard_allocator>(), {0, 1, 2});
    EXPECT_EQ(name_temporaries(to_tformula(a)), expected);
  }
}

/** The ternary form holds exactly when the formula holds.
 * Known limitations of the ternarization, not covered here: `ITE` (treated as a binary operator) and a membership `e in S` where `e` is not a variable in a reified context (kept as `t = (e in S)`). */
TEST(ArenaTernarize, SameMeaning) {
  auto assignments = small_assignments();
  RandomFormulas gen(5, false);
  int checked = 0;
  for(int i = 0; i < 150; ++i) {
    F body = gen.bool_term(3);
    Arena orig;
    Ref r = from_tformula(body, orig);
    Arena a;
    roots_from_tformula(with_decls(body), a);
    ternarize(a, VarEnv<standard_allocator>(), {0, 1, 2});
    for(const auto& sigma : assignments) {
      auto expected = ground_eval(T(orig, r), sigma);
      if(!expected.has_value()) { continue; }
      auto actual = ternary_form_holds(a, sigma);
      if(!actual.has_value()) { continue; }
      ++checked;
      if(*actual != (*expected != 0)) {
        printf("Formula: "); body.print(); printf("\nTernary form: "); a.print(); printf("\nAssignment:");
        for(const auto& [k, v] : sigma) { printf(" %s=%lld", k.to_string().c_str(), v); }
        printf("\n");
      }
      ASSERT_EQ(*actual, *expected != 0) << "formula " << i;
    }
  }
  EXPECT_GT(checked, 10000);
}

TEST(ArenaTernarize, KeepsTheTernaryConstraints) {
  Arena a;
  Ref x = Ref::var(SymID("x"));
  Ref y = Ref::var(SymID("y"));
  Ref z = Ref::var(SymID("z"));
  Ref ex = a.make_exists(SymID("x"), S(S::Int));
  Ref ey = a.make_exists(SymID("y"), S(S::Int));
  Ref ez = a.make_exists(SymID("z"), S(S::Int));
  Ref c1 = a.make(ZLEQ, {x, a.make_int(5)});
  Ref c2 = a.make(ZEQ, {x, a.make(ZMUL, {y, z})});
  for(Ref r : {ex, ey, ez, c1, c2}) { a.push_root(r); }
  size_t bytes = a.bytes();
  ternarize(a);
  ASSERT_EQ(a.roots().size(), 5);
  EXPECT_EQ(a.roots()[0], ex);
  EXPECT_EQ(a.roots()[3], c1);
  EXPECT_EQ(a.roots()[4], c2);
  EXPECT_EQ(a.bytes(), bytes); // Nothing to ternarize: no node is added.
}

TEST(ArenaTernarize, Shapes) {
  // `x + y <= 5` at toplevel: one integer temporary `t = x + y`, and the unary constraint `t <= 5`.
  Arena a;
  Ref x = Ref::var(SymID("x"));
  Ref y = Ref::var(SymID("y"));
  a.push_root(a.make_exists(SymID("x"), S(S::Int)));
  a.push_root(a.make_exists(SymID("y"), S(S::Int)));
  a.push_root(a.make(ZLEQ, {a.make(ZADD, {x, y}), a.make_int(5)}));
  ternarize(a);
  int temporaries = 0;
  std::optional<SymID> t;
  for(size_t i = 0; i < a.roots().size(); ++i) {
    if(a.is_exists(a.roots()[i]) && !a.exists_var(a.roots()[i]).is_named()) {
      ++temporaries;
      t = a.exists_var(a.roots()[i]);
    }
  }
  ASSERT_EQ(temporaries, 1);
  bool has_def = false, has_bound = false;
  for(size_t i = 0; i < a.roots().size(); ++i) {
    T c(a, a.roots()[i]);
    has_def |= c == T(a, a.make(ZEQ, {Ref::var(*t), a.make(ZADD, {x, y})}));
    has_bound |= c == T(a, a.make(ZLEQ, {Ref::var(*t), a.make_int(5)}));
  }
  EXPECT_TRUE(has_def);
  EXPECT_TRUE(has_bound);
}

/** Regression: an equality between a variable (or a constant) and a binary term is reified below the toplevel, instead of being posted as a constraint. */
TEST(ArenaTernarize, NestedEqualityIsReified) {
  auto assignments = small_assignments();
  for(Sig sig : {ZEQ, EQUIV}) {
    // (x + y = 3) \/ b, and (a <=> (x <= y)) \/ b
    F eq = sig == ZEQ
      ? F::make_binary(F::make_binary(var("x"), ZADD, var("y")), ZEQ, F::make_z(3))
      : F::make_binary(var("a"), EQUIV, F::make_binary(var("x"), ZLEQ, var("y")));
    F body = F::make_binary(eq, OR, var("b"));
    Arena orig;
    Ref r = from_tformula(body, orig);
    for(int version = 0; version < 2; ++version) {
      Arena a;
      if(version == 0) {
        roots_from_tformula(with_decls(body), a);
        ternarize(a);
      }
      else {
        roots_from_tformula(ternarize(with_decls(body)), a);
      }
      for(const auto& sigma : assignments) {
        auto expected = ground_eval(T(orig, r), sigma);
        auto actual = ternary_form_holds(a, sigma);
        ASSERT_TRUE(expected.has_value() && actual.has_value());
        EXPECT_EQ(*actual, *expected != 0);
      }
    }
  }
}

/** Regression: a false constraint at toplevel is kept (it was dropped, which made an unsatisfiable formula satisfiable). */
TEST(ArenaTernarize, FalseAtToplevelIsKept) {
  for(F body : {F::make_false(), F::make_z(0), F::make_binary(var("x"), ZLEQ, F::make_z(1))}) {
    F f = with_decls(F::make_binary(body, AND, F::make_binary(var("y"), ZGEQ, F::make_z(0))));
    F t = ternarize(f);
    Arena a;
    roots_from_tformula(f, a);
    ternarize(a);
    bool has_false = false;
    for(size_t i = 0; i < a.roots().size(); ++i) {
      has_false |= a.roots()[i] == Ref::boolean(false);
    }
    EXPECT_EQ(has_false, body.is_false());
    EXPECT_EQ(name_temporaries(to_tformula(a)), name_temporaries(t));
  }
}

/** Regression: the value of a nested modulo is its remainder (it was the dividend). */
TEST(ArenaTernarize, NestedModuloIsTheRemainder) {
  auto assignments = small_assignments();
  for(Sig mod : {ZTMOD, ZFMOD, ZCMOD, ZEMOD}) {
    // (x mod z) != 0 \/ b
    F body = F::make_binary(F::make_binary(F::make_binary(var("x"), mod, var("z")), ZNEQ, F::make_z(0)), OR, var("b"));
    Arena orig;
    Ref r = from_tformula(body, orig);
    Arena a;
    roots_from_tformula(with_decls(body), a);
    ternarize(a);
    for(const auto& sigma : assignments) {
      auto expected = ground_eval(T(orig, r), sigma);
      auto actual = ternary_form_holds(a, sigma);
      if(!expected.has_value() || !actual.has_value()) { continue; }
      EXPECT_EQ(*actual, *expected != 0) << string_of_sig(mod);
    }
  }
}

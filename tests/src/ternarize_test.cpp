// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <set>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/ast.hpp"
#include "ground_eval.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

namespace {
  /** The symbols of the existential quantifiers among the roots of `a`. */
  std::vector<SymID> declared(const Arena& a) {
    std::vector<SymID> res;
    for(Term root : a.roots()) {
      if(a.is_exists(root)) {
        res.push_back(a.exists_var(root));
      }
    }
    return res;
  }

  /** var x, y, z: int; var a, b: bool; and `term`. */
  T with_decls(const T& term) {
    return conj({exists("x", S::Int), exists("y", S::Int), exists("z", S::Int), exists("a", S::Bool), exists("b", S::Bool), term});
  }

  /** The ternary form of `term` (with `constants` introduced first). */
  void ternarize_into(Arena& a, const T& term, const std::vector<int>& constants = {}) {
    set_roots(a, term);
    ternarize(a, VarEnv<standard_allocator>(), constants);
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
        if(is_constant_var(var(x))) {
          env[x] = value_of_constant(var(x));
        }
        else if(!env.contains(x)) {
          temporaries.push_back(x);
        }
      }
    }
    for(bool changed = true; changed; ) {
      changed = false;
      for(size_t i = 0; i < roots.size(); ++i) {
        Term root = roots[i];
        if(!a.is_app_of(root, sig::ZEQ) || a.arity(root) != 2) { continue; }
        Term lhs = a.child(root, 0);
        Term rhs = a.child(root, 1);
        if(lhs.is_var() && !env.contains(lhs.var())) {
          auto v = ground_eval(a, rhs, env);
          if(v.has_value()) { env[lhs.var()] = *v; changed = true; }
        }
        else if(lhs.is_var() && a.is_app_of(rhs, sig::ZADD) && a.arity(rhs) == 2 && a.child(rhs, 0).is_var() && !env.contains(a.child(rhs, 0).var())) {
          auto z = ground_eval(a, a.child(rhs, 1), env);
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
        auto v = ground_eval(a, roots[i], env);
        if(!v.has_value()) { return {}; }
        all = *v != 0;
      }
      if(all) { return true; }
    }
    return false;
  }
}

/** The temporary variables introduced by the ternarization are anonymous: the only named symbols it creates are the constants `__CONSTANT_k`. */
TEST(Ternarize, TemporariesAreAnonymous) {
  // x = y + z * w + 5
  T term = conj({exists("tz_x", S::Int), exists("tz_y", S::Int), exists("tz_z", S::Int), exists("tz_w", S::Int),
    binary(var("tz_x"), sig::ZEQ, app(sig::ZADD, {var("tz_y"), binary(var("tz_z"), sig::ZMUL, var("tz_w")), z(5)}))});
  size_t first_new_id = SymbolTable::instance().size();
  Arena a;
  ternarize_into(a, term);
  size_t end_id = SymbolTable::instance().size();
  ASSERT_GT(end_id, first_new_id);
  for(size_t id = first_new_id; id < end_id; ++id) {
    SymID s = SymID::from_id(static_cast<int>(id));
    if(s.is_named()) {
      EXPECT_TRUE(s.str().starts_with("__CONSTANT_")) << s.str();
    }
  }
  int anonymous = 0;
  for(SymID x : declared(a)) {
    anonymous += !x.is_named();
  }
  EXPECT_GE(anonymous, 2); // At least `z * w` and one partial sum.
  for(Term root : a.roots()) {
    EXPECT_TRUE(is_extended_ternary_form(a, root));
  }
}

TEST(Ternarize, ConstantVariables) {
  EXPECT_TRUE(is_constant_var(var("__CONSTANT_2")));
  EXPECT_EQ(value_of_constant(var("__CONSTANT_2")), 2);
  EXPECT_EQ(value_of_constant(var("__CONSTANT_m3")), -3);
  EXPECT_FALSE(is_constant_var(var("x")));
  EXPECT_FALSE(is_constant_var(var(SymID::fresh())));
  EXPECT_FALSE(is_constant_var(z(2)));
}

/** Ternarizing a formula that already contains anonymous temporaries (e.g. a formula ternarized before) introduces new, distinct ones. */
TEST(Ternarize, NoClashWithExistingTemporaries) {
  SymID t0 = SymID::fresh();
  // t0 = x * y * (x + y)
  T term = conj({exists(t0, S(S::Int)), exists("nc_x", S::Int), exists("nc_y", S::Int),
    binary(var(t0), sig::ZEQ, app(sig::ZMUL, {var("nc_x"), var("nc_y"), binary(var("nc_x"), sig::ZADD, var("nc_y"))}))});
  Arena a;
  ternarize_into(a, term);
  auto vars = declared(a);
  std::set<int> ids;
  for(SymID x : vars) {
    EXPECT_TRUE(ids.insert(x.id()).second) << "variable declared twice: " << x.to_string();
  }
  EXPECT_GT(vars.size(), 3);
  // Ternarizing again keeps the formula (it is already in ternary form) and declares no variable twice.
  ternarize(a);
  std::set<int> ids2;
  for(SymID x : declared(a)) {
    EXPECT_TRUE(ids2.insert(x.id()).second) << "variable declared twice: " << x.to_string();
  }
  EXPECT_EQ(ids, ids2);
}

/** The ternary form holds exactly when the formula holds.
 * Known limitations of the ternarization, not covered here: `sig::ITE` (treated as a binary operator) and a membership `e in S` where `e` is not a variable in a reified context (kept as `t = (e in S)`). */
TEST(Ternarize, SameMeaning) {
  auto assignments = small_assignments();
  RandomFormulas gen(5, false);
  int checked = 0;
  for(int i = 0; i < 150; ++i) {
    T body = gen.bool_term(3);
    Arena a;
    ternarize_into(a, with_decls(body), {0, 1, 2});
    for(const auto& sigma : assignments) {
      auto expected = ground_eval(ta, body, sigma);
      if(!expected.has_value()) { continue; }
      auto actual = ternary_form_holds(a, sigma);
      if(!actual.has_value()) { continue; }
      ++checked;
      if(*actual != (*expected != 0)) {
        printf("Formula: "); ta.print(body, true); printf("\nTernary form: "); a.print(); printf("\nAssignment:");
        for(const auto& [k, v] : sigma) { printf(" %s=%lld", k.to_string().c_str(), v); }
        printf("\n");
      }
      ASSERT_EQ(*actual, *expected != 0) << "formula " << i;
    }
  }
  EXPECT_GT(checked, 10000);
}

/** Every constraint of the ternary form is in extended ternary form, or an extra-logical or membership constraint.
 * Two other shapes are produced, as by the former `TFormula` ternarization: a ground constraint (e.g. `-3 > 3`, from the simplification of a ternary constraint over constants),
 * and the known limitation of a membership `e in S` where `e` is not a variable (kept as `t = (e in S)`). */
TEST(Ternarize, Form) {
  RandomFormulas gen(11);
  for(int i = 0; i < 500; ++i) {
    Arena a;
    ternarize_into(a, with_decls(gen.bool_term(3)), {0, 1, 2});
    for(Term root : a.roots()) {
      Term c = root;
      bool allowed = is_extended_ternary_form(a, c) || (a.is_app(c) && !a.is_builtin(c)) || c.is_bool()
        || (a.is_app(c) && (a.op(c) == sig::MINIMIZE || a.op(c) == sig::MAXIMIZE || a.op(c) == sig::IN))
        || num_vars(a, c) == 0
        || (a.is_binary(c) && a.op(c) == sig::ZEQ && a.child(c, 0).is_var() && a.is_binary(a.child(c, 1)) && a.op(a.child(c, 1)) == sig::IN);
      if(!allowed) {
        ::testing::internal::CaptureStdout();
        a.print(c, true);
        ADD_FAILURE() << "Not in ternary form: " << ::testing::internal::GetCapturedStdout();
      }
    }
  }
}

TEST(Ternarize, KeepsTheTernaryConstraints) {
  Arena a;
  Term x = Term::var(SymID("x"));
  Term y = Term::var(SymID("y"));
  Term z = Term::var(SymID("z"));
  Term ex = a.make_exists(SymID("x"), S(S::Int));
  Term ey = a.make_exists(SymID("y"), S(S::Int));
  Term ez = a.make_exists(SymID("z"), S(S::Int));
  Term c1 = a.make(sig::ZLEQ, {x, a.make_int(5)});
  Term c2 = a.make(sig::ZEQ, {x, a.make(sig::ZMUL, {y, z})});
  for(Term root : {ex, ey, ez, c1, c2}) { a.push_root(root); }
  size_t bytes = a.bytes();
  ternarize(a);
  ASSERT_EQ(a.roots().size(), 5);
  EXPECT_EQ(a.roots()[0], ex);
  EXPECT_EQ(a.roots()[3], c1);
  EXPECT_EQ(a.roots()[4], c2);
  EXPECT_EQ(a.bytes(), bytes); // Nothing to ternarize: no block is added.
}

TEST(Ternarize, Shapes) {
  // `x + y <= 5` at toplevel: one integer temporary `t = x + y`, and the unary constraint `t <= 5`.
  Arena a;
  Term x = Term::var(SymID("x"));
  Term y = Term::var(SymID("y"));
  a.push_root(a.make_exists(SymID("x"), S(S::Int)));
  a.push_root(a.make_exists(SymID("y"), S(S::Int)));
  a.push_root(a.make(sig::ZLEQ, {a.make(sig::ZADD, {x, y}), a.make_int(5)}));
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
    Term c = a.roots()[i];
    has_def |= a.equal(c, a.make(sig::ZEQ, {Term::var(*t), a.make(sig::ZADD, {x, y})}));
    has_bound |= a.equal(c, a.make(sig::ZLEQ, {Term::var(*t), a.make_int(5)}));
  }
  EXPECT_TRUE(has_def);
  EXPECT_TRUE(has_bound);
}

/** Regression: an equality between a variable (or a constant) and a binary term is reified below the toplevel, instead of being posted as a constraint. */
TEST(Ternarize, NestedEqualityIsReified) {
  auto assignments = small_assignments();
  for(SymID sig : {sig::ZEQ, sig::EQUIV}) {
    // (x + y = 3) \/ b, and (a <=> (x <= y)) \/ b
    T eq = sig == sig::ZEQ
      ? binary(binary(var("x"), sig::ZADD, var("y")), sig::ZEQ, z(3))
      : binary(var("a"), sig::EQUIV, binary(var("x"), sig::ZLEQ, var("y")));
    T body = binary(eq, sig::OR, var("b"));
    Arena a;
    ternarize_into(a, with_decls(body));
    for(const auto& sigma : assignments) {
      auto expected = ground_eval(ta, body, sigma);
      auto actual = ternary_form_holds(a, sigma);
      ASSERT_TRUE(expected.has_value() && actual.has_value());
      EXPECT_EQ(*actual, *expected != 0);
    }
  }
}

/** Regression: a false constraint at toplevel is kept (it was dropped, which made an unsatisfiable formula satisfiable). */
TEST(Ternarize, FalseAtToplevelIsKept) {
  auto assignments = small_assignments();
  for(T body : {boolean(false), z(0), binary(var("x"), sig::ZLEQ, z(1))}) {
    T term = binary(body, sig::AND, binary(var("y"), sig::ZGEQ, z(0)));
    Arena a;
    ternarize_into(a, with_decls(term));
    bool has_false = false;
    for(size_t i = 0; i < a.roots().size(); ++i) {
      has_false |= a.roots()[i] == Term::boolean(false);
    }
    EXPECT_EQ(has_false, ta.is_false(body));
    for(const auto& sigma : assignments) {
      auto expected = ground_eval(ta, term, sigma);
      auto actual = ternary_form_holds(a, sigma);
      ASSERT_TRUE(expected.has_value() && actual.has_value());
      EXPECT_EQ(*actual, *expected != 0);
    }
  }
}

/** Regression: the value of a nested modulo is its remainder (it was the dividend). */
TEST(Ternarize, NestedModuloIsTheRemainder) {
  auto assignments = small_assignments();
  for(SymID mod : {sig::ZTMOD, sig::ZFMOD, sig::ZCMOD, sig::ZEMOD}) {
    // (x mod z) != 0 \/ b
    T body = binary(binary(binary(var("x"), mod, var("z")), sig::ZNEQ, z(0)), sig::OR, var("b"));
    Arena a;
    ternarize_into(a, with_decls(body));
    for(const auto& sigma : assignments) {
      auto expected = ground_eval(ta, body, sigma);
      auto actual = ternary_form_holds(a, sigma);
      if(!expected.has_value() || !actual.has_value()) { continue; }
      EXPECT_EQ(*actual, *expected != 0) << string_of_sig(mod);
    }
  }
}

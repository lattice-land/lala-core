// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/formula_arena.hpp"
#include "builders.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

namespace {
  /** `var x:Z, var y:Z, var a:R, var r:R, var b:B, var s:S(Z), var t:S(Z)` and the formula `f`. */
  T with_decls(const T& f) {
    return conj({exists("x", S::Int), exists("y", S::Int), exists("a", S::Real), exists("r", S::Real), exists("b", S::Bool),
      exists(SymID("s"), S(S::Set, S(S::Int))), exists(SymID("t"), S(S::Set, S(S::Int))), f});
  }

  /** Run `check` on `f`. */
  template <class Check>
  void on(const T& f, Check check) {
    check(f);
  }

  void expect_sort(const T& f, S::Tag tag) {
    auto s = f.sort();
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->tag, tag);
  }

  void expect_wellformed(const T& f) {
    WFDiagnostic<standard_allocator> diag;
    bool res = is_wellformed(with_decls(f), VarEnv<standard_allocator>(), diag);
    if(!res) { diag.print(); }
    EXPECT_TRUE(res);
    // The formula held by an arena: the conjunction of its roots.
    Arena arena;
    set_roots(arena, with_decls(f));
    EXPECT_TRUE(is_wellformed(arena));
  }

  /** The diagnostic of the ill-formed formula `g` (a formula, or an arena): its message, and the printed subformula. */
  template <class G>
  std::pair<std::string, std::string> diagnostic_of(const G& g, const VarEnv<standard_allocator>& env = VarEnv<standard_allocator>()) {
    WFDiagnostic<standard_allocator> diag;
    EXPECT_FALSE(is_wellformed(g, env, diag));
    ::testing::internal::CaptureStdout();
    diag.print();
    return {diag.message, ::testing::internal::GetCapturedStdout()};
  }

  /** `f` is ill-formed, and the diagnostic message contains `msg`; the formula held by an arena (whose roots are the conjuncts of `f`) gives the same diagnostic. */
  void expect_illformed(const T& f, const std::string& msg, const VarEnv<standard_allocator>& env = VarEnv<standard_allocator>(), bool decls = true) {
    T g = decls ? with_decls(f) : f;
    auto d1 = diagnostic_of(g, env);
    EXPECT_NE(d1.first.find(msg), std::string::npos) << "message: " << d1.first;
    Arena roots;
    set_roots(roots, g);
    auto d2 = diagnostic_of(roots, env);
    EXPECT_EQ(d1, d2);
  }

  /** `f` simplified by `eval`. */
  T evaluated(const T& f) {
    return term(eval(test_arena(), f.ref()));
  }

  /** The negation of `f`, if any. */
  std::optional<T> negated(const T& f) {
    auto n = negate(test_arena(), f.ref());
    if(!n.has_value()) {
      return {};
    }
    return term(*n);
  }
}

TEST(SortedSignature, SortFromSymbol) {
  expect_sort(binary(var("x"), ZADD, var("y")), S::Int);
  expect_sort(binary(var("a"), RADD, var("r")), S::Real);
  expect_sort(unary(INT2REAL, var("x")), S::Real);
  expect_sort(unary(FLOOR, var("a")), S::Int);
  expect_sort(unary(BOOL2INT, var("b")), S::Int);
  expect_sort(unary(INT2BOOL, var("x")), S::Bool);
  expect_sort(binary(var("x"), ZLEQ, var("y")), S::Bool);
  expect_sort(binary(var("a"), RLT, var("r")), S::Bool);
  expect_sort(binary(var("s"), EQ, var("t")), S::Bool);
  expect_sort(unary(CARD, var("s")), S::Int);
  expect_sort(binary(var("x"), ZEMOD, var("y")), S::Int);
  expect_sort(unary(RSIN, var("a")), S::Real);
  expect_sort(binary(var("x"), AND, var("y")), S::Bool);
}

TEST(SortedSignature, SortFromArguments) {
  auto u = binary(set_z(1, 1), UNION, set_z(2, 2)).sort();
  ASSERT_TRUE(u.has_value());
  EXPECT_TRUE(*u == S(S::Set, S(S::Int)));
  EXPECT_FALSE(binary(var("s"), UNION, var("t")).sort().has_value());
  expect_sort(app(ITE, {var("c"), z(1), var("x")}), S::Int);
}

TEST(SortedSignature, SortUnchanged) {
  EXPECT_FALSE(var("x").sort().has_value());
  EXPECT_FALSE(app("search", {}).sort().has_value());
  expect_sort(exists("x", S::Real), S::Real); // the sort of the quantified variable.
  expect_sort(z(1), S::Int);
  expect_sort(real(1.5), S::Real);
  expect_sort(boolean(true), S::Bool);
}

TEST(SortedSignature, EvalConversions) {
  EXPECT_TRUE(evaluated(unary(BOOL2INT, boolean(true))) == z(1));
  EXPECT_TRUE(evaluated(unary(BOOL2INT, boolean(false))) == z(0));
  EXPECT_TRUE(evaluated(unary(INT2BOOL, z(0))) == boolean(false));
  EXPECT_TRUE(evaluated(unary(INT2BOOL, z(-3))) == boolean(true));
  EXPECT_TRUE(evaluated(binary(z(2), ZADD, z(3))) == z(5));
}

TEST(SortedSignature, Negation) {
  auto f = negated(binary(var("x"), ZLEQ, var("y")));
  ASSERT_TRUE(f.has_value());
  EXPECT_EQ(f->sig(), ZGT);
  auto g = negated(binary(var("a"), REQ, var("r")));
  ASSERT_TRUE(g.has_value());
  EXPECT_EQ(g->sig(), RNEQ);
  auto h = negated(binary(var("s"), LT, var("t")));
  ASSERT_TRUE(h.has_value());
  EXPECT_EQ(h->sig(), GEQ);
}

namespace {
  /** The ternary form of `f` (with the declarations `var a:B, var b:B`) contains the unary constraints `expected`, and no reified constraint. */
  void expect_unary_ternary_form(const T& f, const std::vector<T>& expected) {
    Arena t;
    set_roots(t, conj({exists("a", S::Bool), exists("b", S::Bool), f}));
    ternarize(t);
    for(Ref r : t.roots()) {
      EXPECT_FALSE(num_vars(T(t, r)) > 1) << "reified constraint in the ternary form";
    }
    for(const auto& e : expected) {
      bool found = false;
      for(Ref r : t.roots()) {
        found |= T(t, r) == e;
      }
      EXPECT_TRUE(found);
    }
  }

  T var_eq(const char* name, int v) { return binary(var(name), ZEQ, z(v)); }
}

TEST(SortedSignature, TernarizeBooleanToplevel) {
  // `bool2int(b)` at toplevel is not well-formed, but the ternary form is a lower-level language where Booleans are integers.
  expect_unary_ternary_form(unary(BOOL2INT, var("b")), {var_eq("b", 1)});
  expect_unary_ternary_form(var("b"), {var_eq("b", 1)});
  expect_unary_ternary_form(unary(NOT, var("b")), {var_eq("b", 0)});
  // `bool_lt(a, b)` in FlatZinc is `not a /\ b`.
  expect_unary_ternary_form(binary(unary(NOT, var("a")), AND, var("b")), {var_eq("a", 0), var_eq("b", 1)});
  // An integer variable at toplevel holds when it is different from 0 (reified, as `x != 0` is not an interval).
  Arena t;
  set_roots(t, binary(exists("x", S::Int), AND, var("x")));
  ternarize(t);
  bool reified = false;
  for(Ref r : t.roots()) {
    reified |= num_vars(T(t, r)) > 1;
  }
  EXPECT_TRUE(reified);
}

TEST(SortedSignature, EqualityOfSort) {
  EXPECT_EQ(eq_of_sort(S(S::Bool)), EQUIV);
  EXPECT_EQ(eq_of_sort(S(S::Int)), ZEQ);
  EXPECT_EQ(eq_of_sort(S(S::Real)), REQ);
  EXPECT_EQ(eq_of_sort(S(S::Set, S(S::Int))), EQ);
  EXPECT_EQ(eq_of_result(ZADD), ZEQ);
  EXPECT_EQ(eq_of_result(RADD), REQ);
  EXPECT_EQ(eq_of_result(ZLEQ), EQUIV);
  EXPECT_EQ(eq_of_result(UNION), EQ); // the result sort depends on the arguments.
  EXPECT_EQ(eq_of_value(z(1)), ZEQ);
  EXPECT_EQ(eq_of_value(real(1.5)), REQ);
  EXPECT_EQ(eq_of_value(boolean(true)), EQUIV);
  EXPECT_EQ(eq_of_value(set_z(1, 2)), EQ);
  EXPECT_EQ(eq_of_decl(exists("b", S::Bool)), EQUIV);
  EXPECT_EQ(eq_of_decl(binary(exists("x", S::Int), AND, var("x"))), ZEQ);
  EXPECT_EQ(eq_of_decl(var("x")), EQ);
}

TEST(SortedSignature, InstantiateOp) {
  // Constants.
  EXPECT_EQ(instantiate_op(GEQ, z(1)), ZGEQ);
  EXPECT_EQ(instantiate_op(LT, real(1.5)), RLT);
  EXPECT_EQ(instantiate_op(EQ, boolean(true)), ZEQ);
  // Sets keep the polymorphic comparison (lexicographic order).
  EXPECT_EQ(instantiate_op(LEQ, set_z(1, 2)), LEQ);
  EXPECT_EQ(instantiate_op(EQ, set_z(1, 2)), EQ);
  EXPECT_EQ(instantiate_op(GEQ, binary(set_z(1, 1), UNION, set_z(2, 2))), GEQ);
  // The sort of an application comes from its head symbol.
  EXPECT_EQ(instantiate_op(NEQ, binary(var("x"), ZADD, var("y"))), ZNEQ);
  EXPECT_EQ(instantiate_op(GT, binary(var("a"), RADD, var("r"))), RGT);
  EXPECT_EQ(instantiate_op(LEQ, unary(INT2REAL, var("x"))), RLEQ);
  // Without an environment, the sort of a variable is unknown: integers by default.
  EXPECT_EQ(instantiate_op(EQ, var("x")), ZEQ);
}

TEST(SortedSignature, WellFormed) {
  // Integers.
  expect_wellformed(binary(binary(var("x"), ZADD, z(1)), ZLEQ, var("y")));
  expect_wellformed(binary(binary(var("x"), ZEMOD, var("y")), ZEQ, z(0)));
  // Real numbers and conversions.
  expect_wellformed(binary(binary(unary(INT2REAL, var("x")), RADD, var("r")), REQ, real(2.5)));
  expect_wellformed(binary(unary(FLOOR, var("a")), ZEQ, var("x")));
  expect_wellformed(binary(unary(RSQRT, var("a")), RLEQ, binary(var("r"), RNROOT, z(3))));
  // Reification: the Boolean is converted to an integer.
  expect_wellformed(binary(
    binary(unary(BOOL2INT, binary(var("x"), ZGT, z(4))), ZADD, unary(BOOL2INT, var("b"))),
    ZNEQ, z(2)));
  expect_wellformed(binary(var("b"), EQUIV, binary(var("x"), ZLEQ, var("y"))));
  expect_wellformed(binary(unary(INT2BOOL, var("x")), AND, var("b")));
  // Sets and polymorphic comparisons.
  expect_wellformed(binary(var("s"), EQ, var("t")));
  expect_wellformed(binary(var("s"), LEQ, binary(var("t"), UNION, set_z(1, 3))));
  expect_wellformed(binary(var("s"), SUBSETEQ, empty_set()));
  expect_wellformed(binary(var("x"), IN, set_z(0, 5)));
  expect_wellformed(binary(unary(CARD, var("s")), ZLEQ, z(2)));
  expect_wellformed(binary(var("b"), EQ, boolean(true)));
  // Objective and extended symbols.
  expect_wellformed(unary(MINIMIZE, var("a")));
  expect_wellformed(app("search", {}));
}

TEST(SortedSignature, IllFormed) {
  expect_illformed(binary(var("x"), RADD, var("r")), "int2real");
  expect_illformed(binary(var("z"), ZLEQ, z(1)), "Undeclared variable `z`");
  expect_illformed(binary(var("a"), ZLEQ, var("r")), "floor");
  expect_illformed(binary(var("b"), ZADD, var("x")), "bool2int");
  expect_illformed(binary(var("x"), AND, var("b")), "int2bool");
  expect_illformed(binary(var("s"), EQ, var("x")), "same sort");
  expect_illformed(unary(ZLEQ, var("x")), "expects 2 argument(s)");
  expect_illformed(binary(var("x"), IN, set_of({z(1), z(2), real(1.5), real(2.5)})), "same sort");
  expect_illformed(binary(var("a"), IN, set_z(0, 1)), "`in` expects an element of sort Int");
  expect_illformed(unary(MAXIMIZE, var("s")), "Int or Real");
  // A formula has the sort Bool, also at toplevel: an integer term is not a formula.
  expect_illformed(unary(BOOL2INT, var("b")), "`and` expects an argument of sort Bool");
  {
    WFDiagnostic<standard_allocator> d;
    EXPECT_FALSE(is_wellformed(unary(BOOL2INT, boolean(true)), VarEnv<standard_allocator>(), d));
    EXPECT_NE(d.message.find("A formula must have the sort Bool, but this term has sort Int (use `int2bool`"), std::string::npos) << "message: " << d.message;
    EXPECT_FALSE(is_wellformed(binary(exists("x", S::Int), AND, var("x"))));
    EXPECT_FALSE(is_wellformed(z(1)));
    EXPECT_FALSE(is_wellformed(real(1.5)));
    EXPECT_TRUE(is_wellformed(boolean(true)));
  }
  expect_illformed(unary(BOOL2INT, boolean(true)), "A formula must have the sort Bool, but this term has sort Int (use `int2bool`", VarEnv<standard_allocator>(), false);
  // Among several conjuncts (or roots), an integer term is reported as an argument of the toplevel conjunction.
  // (`with_decls` adds 7 declarations before them.)
  expect_illformed(binary(unary(BOOL2INT, var("b")), AND, binary(var("x"), ZLEQ, z(1))), "`and` expects an argument of sort Bool, but argument 8 has sort Int");
  // Conflicting declarations.
  expect_illformed(binary(exists("x", S::Int), AND, exists("x", S::Real)), "declared with the sorts", VarEnv<standard_allocator>(), false);
}

TEST(SortedSignature, Environment) {
  VarEnv<standard_allocator> env;
  env.extends_vars(0, SymID("x"), S(S::Int));
  EXPECT_TRUE(is_wellformed(binary(var("x"), ZLEQ, z(1)), env));
  EXPECT_FALSE(is_wellformed(binary(var("x"), RLEQ, real(1.0)), env));
  // A declaration conflicting with the environment.
  EXPECT_FALSE(is_wellformed(exists("x", S::Bool), env));
  expect_illformed(exists("x", S::Bool), "declared", env, false);
  expect_illformed(binary(var("x"), RLEQ, real(1.0)), "", env, false);
  on(unary(INT2REAL, var("x")), [&](const auto& g) {
    auto s = sort_of_term(g, env);
    ASSERT_TRUE(s.has_value());
    EXPECT_TRUE(s->is_real());
  });
  on(binary(var("x"), RADD, var("x")), [&](const auto& g) {
    EXPECT_FALSE(sort_of_term(g, env).has_value());
  });
}

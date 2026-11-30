// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/formula_arena.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;
using S = Sort<standard_allocator>;

namespace {
  F var(const char* name) { return F::make_lvar(SymID(name)); }
  F exists(const char* name, S::Tag tag) { return F::make_exists(SymID(name), S(tag)); }
  F real(double r) { return F::make_real(r, r); }
  F set_z(logic_int l, logic_int u) {
    logic_set<F> s(1);
    s[0] = battery::make_tuple(F::make_z(l), F::make_z(u));
    return F::make_set(std::move(s));
  }
  F empty_set() { return F::make_set(logic_set<F>()); }

  /** `var x:Z, var y:Z, var a:R, var r:R, var b:B, var s:S(Z), var t:S(Z)` and the formula `f`. */
  F with_decls(F f) {
    F::Sequence seq;
    seq.push_back(exists("x", S::Int));
    seq.push_back(exists("y", S::Int));
    seq.push_back(exists("a", S::Real));
    seq.push_back(exists("r", S::Real));
    seq.push_back(exists("b", S::Bool));
    seq.push_back(F::make_exists(SymID("s"), S(S::Set, S(S::Int))));
    seq.push_back(F::make_exists(SymID("t"), S(S::Set, S(S::Int))));
    seq.push_back(std::move(f));
    return F::make_nary(AND, std::move(seq));
  }

  using Arena = FormulaArena<standard_allocator>;
  using T = Term<standard_allocator>;

  /** Run `check` on `f`, and on the same formula as a `Term` of a `FormulaArena`: the read-only algorithms work on both representations. */
  template <class Check>
  void on_both(const F& f, Check check) {
    check(f);
    Arena arena;
    Ref r = from_tformula(f, arena);
    check(T(arena, r));
  }

  void expect_sort(const F& f, S::Tag tag) {
    on_both(f, [&](const auto& g) {
      auto s = g.sort();
      ASSERT_TRUE(s.has_value());
      EXPECT_EQ(s->tag, tag);
    });
  }

  void expect_wellformed(const F& f) {
    on_both(with_decls(f), [](const auto& g) {
      WFDiagnostic<standard_allocator> diag;
      bool res = is_wellformed(g, VarEnv<standard_allocator>(), diag);
      if(!res) { diag.print(); }
      EXPECT_TRUE(res);
    });
    // The formula held by an arena: the conjunction of its roots.
    Arena arena;
    roots_from_tformula(with_decls(f), arena);
    EXPECT_TRUE(is_wellformed(arena));
  }

  /** The diagnostic of the ill-formed formula `g` (a formula, or an arena): its message, and the printed subformula. */
  template <class G>
  std::pair<std::string, std::string> diagnostic_of(const G& g, const VarEnv<standard_allocator>& env = VarEnv<standard_allocator>()) {
    WFDiagnostic<standard_allocator> diag;
    EXPECT_FALSE(is_wellformed(g, env, diag));
    testing::internal::CaptureStdout();
    diag.print();
    return {diag.message, testing::internal::GetCapturedStdout()};
  }

  /** `f` is ill-formed, and the diagnostic message contains `msg`; both representations give the same diagnostic. */
  void expect_illformed(const F& f, const std::string& msg, const VarEnv<standard_allocator>& env = VarEnv<standard_allocator>(), bool decls = true) {
    F g = decls ? with_decls(f) : f;
    auto d1 = diagnostic_of(g, env);
    EXPECT_NE(d1.first.find(msg), std::string::npos) << "message: " << d1.first;
    Arena arena;
    Ref r = from_tformula(g, arena);
    auto d2 = diagnostic_of(T(arena, r), env);
    EXPECT_EQ(d1, d2);
    // The formula held by an arena (its roots are the conjuncts of `g`) gives the same diagnostic.
    Arena roots;
    roots_from_tformula(g, roots);
    auto d3 = diagnostic_of(roots, env);
    EXPECT_EQ(d1, d3);
  }
}

TEST(SortedSignature, SortFromSymbol) {
  expect_sort(F::make_binary(var("x"), ZADD, var("y")), S::Int);
  expect_sort(F::make_binary(var("a"), RADD, var("r")), S::Real);
  expect_sort(F::make_unary(INT2REAL, var("x")), S::Real);
  expect_sort(F::make_unary(FLOOR, var("a")), S::Int);
  expect_sort(F::make_unary(BOOL2INT, var("b")), S::Int);
  expect_sort(F::make_unary(INT2BOOL, var("x")), S::Bool);
  expect_sort(F::make_binary(var("x"), ZLEQ, var("y")), S::Bool);
  expect_sort(F::make_binary(var("a"), RLT, var("r")), S::Bool);
  expect_sort(F::make_binary(var("s"), EQ, var("t")), S::Bool);
  expect_sort(F::make_unary(CARD, var("s")), S::Int);
  expect_sort(F::make_binary(var("x"), ZEMOD, var("y")), S::Int);
  expect_sort(F::make_unary(RSIN, var("a")), S::Real);
  expect_sort(F::make_binary(var("x"), AND, var("y")), S::Bool);
}

TEST(SortedSignature, SortFromArguments) {
  auto u = F::make_binary(set_z(1, 1), UNION, set_z(2, 2)).sort();
  ASSERT_TRUE(u.has_value());
  EXPECT_TRUE(*u == S(S::Set, S(S::Int)));
  EXPECT_FALSE(F::make_binary(var("s"), UNION, var("t")).sort().has_value());
  F::Sequence ite;
  ite.push_back(var("c"));
  ite.push_back(F::make_z(1));
  ite.push_back(var("x"));
  expect_sort(F::make_nary(ITE, std::move(ite)), S::Int);
}

TEST(SortedSignature, SortUnchanged) {
  EXPECT_FALSE(var("x").sort().has_value());
  EXPECT_FALSE(F::make_nary(battery::string<standard_allocator>("search"), F::Sequence()).sort().has_value());
  expect_sort(exists("x", S::Real), S::Real); // the sort of the quantified variable.
  expect_sort(F::make_z(1), S::Int);
  expect_sort(real(1.5), S::Real);
  expect_sort(F::make_bool(true), S::Bool);
}

TEST(SortedSignature, EvalConversions) {
  EXPECT_EQ(eval(F::make_unary(BOOL2INT, F::make_bool(true))), F::make_z(1));
  EXPECT_EQ(eval(F::make_unary(BOOL2INT, F::make_bool(false))), F::make_z(0));
  EXPECT_EQ(eval(F::make_unary(INT2BOOL, F::make_z(0))), F::make_false());
  EXPECT_EQ(eval(F::make_unary(INT2BOOL, F::make_z(-3))), F::make_true());
  EXPECT_EQ(eval(F::make_binary(F::make_z(2), ZADD, F::make_z(3))), F::make_z(5));
}

TEST(SortedSignature, Negation) {
  auto f = negate(F::make_binary(var("x"), ZLEQ, var("y")));
  ASSERT_TRUE(f.has_value());
  EXPECT_EQ(f->sig(), ZGT);
  auto g = negate(F::make_binary(var("a"), REQ, var("r")));
  ASSERT_TRUE(g.has_value());
  EXPECT_EQ(g->sig(), RNEQ);
  auto h = negate(F::make_binary(var("s"), LT, var("t")));
  ASSERT_TRUE(h.has_value());
  EXPECT_EQ(h->sig(), GEQ);
}

namespace {
  /** The ternary form of `f` (with the declarations `var a:B, var b:B`) contains the unary constraints `expected`, and no reified constraint. */
  void expect_unary_ternary_form(const F& f, const std::vector<F>& expected) {
    F::Sequence seq;
    seq.push_back(exists("a", S::Bool));
    seq.push_back(exists("b", S::Bool));
    seq.push_back(f);
    auto t = ternarize(F::make_nary(AND, std::move(seq)));
    ASSERT_TRUE(t.is(F::Seq) && t.sig() == AND);
    for(int i = 0; i < t.seq().size(); ++i) {
      EXPECT_FALSE(num_vars(t.seq(i)) > 1) << "reified constraint in the ternary form";
    }
    for(const auto& e : expected) {
      bool found = false;
      for(int i = 0; i < t.seq().size(); ++i) {
        found |= t.seq(i) == e;
      }
      EXPECT_TRUE(found);
    }
  }

  F var_eq(const char* name, int v) { return F::make_binary(var(name), ZEQ, F::make_z(v)); }
}

TEST(SortedSignature, TernarizeBooleanToplevel) {
  // `bool2int(b)` at toplevel is not well-formed, but the ternary form is a lower-level language where Booleans are integers.
  expect_unary_ternary_form(F::make_unary(BOOL2INT, var("b")), {var_eq("b", 1)});
  expect_unary_ternary_form(var("b"), {var_eq("b", 1)});
  expect_unary_ternary_form(F::make_unary(NOT, var("b")), {var_eq("b", 0)});
  // `bool_lt(a, b)` in FlatZinc is `not a /\ b`.
  expect_unary_ternary_form(F::make_binary(F::make_unary(NOT, var("a")), AND, var("b")), {var_eq("a", 0), var_eq("b", 1)});
  // An integer variable at toplevel holds when it is different from 0 (reified, as `x != 0` is not an interval).
  auto t = ternarize(F::make_binary(exists("x", S::Int), AND, var("x")));
  bool reified = false;
  for(int i = 0; i < t.seq().size(); ++i) {
    reified |= num_vars(t.seq(i)) > 1;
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
  EXPECT_EQ(eq_of_value(F::make_z(1)), ZEQ);
  EXPECT_EQ(eq_of_value(real(1.5)), REQ);
  EXPECT_EQ(eq_of_value(F::make_bool(true)), EQUIV);
  EXPECT_EQ(eq_of_value(set_z(1, 2)), EQ);
  EXPECT_EQ(eq_of_decl(exists("b", S::Bool)), EQUIV);
  EXPECT_EQ(eq_of_decl(F::make_binary(exists("x", S::Int), AND, var("x"))), ZEQ);
  EXPECT_EQ(eq_of_decl(var("x")), EQ);
}

TEST(SortedSignature, InstantiateOp) {
  // Constants.
  EXPECT_EQ(instantiate_op(GEQ, F::make_z(1)), ZGEQ);
  EXPECT_EQ(instantiate_op(LT, real(1.5)), RLT);
  EXPECT_EQ(instantiate_op(EQ, F::make_bool(true)), ZEQ);
  // Sets keep the polymorphic comparison (lexicographic order).
  EXPECT_EQ(instantiate_op(LEQ, set_z(1, 2)), LEQ);
  EXPECT_EQ(instantiate_op(EQ, set_z(1, 2)), EQ);
  EXPECT_EQ(instantiate_op(GEQ, F::make_binary(set_z(1, 1), UNION, set_z(2, 2))), GEQ);
  // The sort of an application comes from its head symbol.
  EXPECT_EQ(instantiate_op(NEQ, F::make_binary(var("x"), ZADD, var("y"))), ZNEQ);
  EXPECT_EQ(instantiate_op(GT, F::make_binary(var("a"), RADD, var("r"))), RGT);
  EXPECT_EQ(instantiate_op(LEQ, F::make_unary(INT2REAL, var("x"))), RLEQ);
  // Without an environment, the sort of a variable is unknown: integers by default.
  EXPECT_EQ(instantiate_op(EQ, var("x")), ZEQ);
}

TEST(SortedSignature, WellFormed) {
  // Integers.
  expect_wellformed(F::make_binary(F::make_binary(var("x"), ZADD, F::make_z(1)), ZLEQ, var("y")));
  expect_wellformed(F::make_binary(F::make_binary(var("x"), ZEMOD, var("y")), ZEQ, F::make_z(0)));
  // Real numbers and conversions.
  expect_wellformed(F::make_binary(F::make_binary(F::make_unary(INT2REAL, var("x")), RADD, var("r")), REQ, real(2.5)));
  expect_wellformed(F::make_binary(F::make_unary(FLOOR, var("a")), ZEQ, var("x")));
  expect_wellformed(F::make_binary(F::make_unary(RSQRT, var("a")), RLEQ, F::make_binary(var("r"), RNROOT, F::make_z(3))));
  // Reification: the Boolean is converted to an integer.
  expect_wellformed(F::make_binary(
    F::make_binary(F::make_unary(BOOL2INT, F::make_binary(var("x"), ZGT, F::make_z(4))), ZADD, F::make_unary(BOOL2INT, var("b"))),
    ZNEQ, F::make_z(2)));
  expect_wellformed(F::make_binary(var("b"), EQUIV, F::make_binary(var("x"), ZLEQ, var("y"))));
  expect_wellformed(F::make_binary(F::make_unary(INT2BOOL, var("x")), AND, var("b")));
  // Sets and polymorphic comparisons.
  expect_wellformed(F::make_binary(var("s"), EQ, var("t")));
  expect_wellformed(F::make_binary(var("s"), LEQ, F::make_binary(var("t"), UNION, set_z(1, 3))));
  expect_wellformed(F::make_binary(var("s"), SUBSETEQ, empty_set()));
  expect_wellformed(F::make_binary(var("x"), IN, set_z(0, 5)));
  expect_wellformed(F::make_binary(F::make_unary(CARD, var("s")), ZLEQ, F::make_z(2)));
  expect_wellformed(F::make_binary(var("b"), EQ, F::make_bool(true)));
  // Objective and extended symbols.
  expect_wellformed(F::make_unary(MINIMIZE, var("a")));
  expect_wellformed(F::make_nary(battery::string<standard_allocator>("search"), F::Sequence()));
}

TEST(SortedSignature, IllFormed) {
  expect_illformed(F::make_binary(var("x"), RADD, var("r")), "int2real");
  expect_illformed(F::make_binary(var("z"), ZLEQ, F::make_z(1)), "Undeclared variable `z`");
  expect_illformed(F::make_binary(var("a"), ZLEQ, var("r")), "floor");
  expect_illformed(F::make_binary(var("b"), ZADD, var("x")), "bool2int");
  expect_illformed(F::make_binary(var("x"), AND, var("b")), "int2bool");
  expect_illformed(F::make_binary(var("s"), EQ, var("x")), "same sort");
  expect_illformed(F::make_unary(ZLEQ, var("x")), "expects 2 argument(s)");
  {
    logic_set<F> s(2);
    s[0] = battery::make_tuple(F::make_z(1), F::make_z(2));
    s[1] = battery::make_tuple(real(1.5), real(2.5));
    expect_illformed(F::make_binary(var("x"), IN, F::make_set(std::move(s))), "same sort");
  }
  expect_illformed(F::make_binary(var("a"), IN, set_z(0, 1)), "`in` expects an element of sort Int");
  expect_illformed(F::make_unary(MAXIMIZE, var("s")), "Int or Real");
  // A formula has the sort Bool, also at toplevel: an integer term is not a formula.
  expect_illformed(F::make_unary(BOOL2INT, var("b")), "`and` expects an argument of sort Bool");
  {
    WFDiagnostic<standard_allocator> d;
    EXPECT_FALSE(is_wellformed(F::make_unary(BOOL2INT, F::make_bool(true)), VarEnv<standard_allocator>(), d));
    EXPECT_NE(d.message.find("A formula must have the sort Bool, but this term has sort Int (use `int2bool`"), std::string::npos) << "message: " << d.message;
    EXPECT_FALSE(is_wellformed(F::make_binary(exists("x", S::Int), AND, var("x"))));
    EXPECT_FALSE(is_wellformed(F::make_z(1)));
    EXPECT_FALSE(is_wellformed(real(1.5)));
    EXPECT_TRUE(is_wellformed(F::make_bool(true)));
  }
  expect_illformed(F::make_unary(BOOL2INT, F::make_bool(true)), "A formula must have the sort Bool, but this term has sort Int (use `int2bool`", VarEnv<standard_allocator>(), false);
  // Among several conjuncts (or roots), an integer term is reported as an argument of the toplevel conjunction.
  // (`with_decls` adds 7 declarations before them.)
  expect_illformed(F::make_binary(F::make_unary(BOOL2INT, var("b")), AND, F::make_binary(var("x"), ZLEQ, F::make_z(1))), "`and` expects an argument of sort Bool, but argument 8 has sort Int");
  // Conflicting declarations.
  expect_illformed(F::make_binary(exists("x", S::Int), AND, exists("x", S::Real)), "declared with the sorts", VarEnv<standard_allocator>(), false);
}

TEST(SortedSignature, Environment) {
  VarEnv<standard_allocator> env;
  env.extends_vars(0, SymID("x"), S(S::Int));
  EXPECT_TRUE(is_wellformed(F::make_binary(var("x"), ZLEQ, F::make_z(1)), env));
  EXPECT_FALSE(is_wellformed(F::make_binary(var("x"), RLEQ, real(1.0)), env));
  // A declaration conflicting with the environment.
  EXPECT_FALSE(is_wellformed(exists("x", S::Bool), env));
  expect_illformed(exists("x", S::Bool), "declared", env, false);
  expect_illformed(F::make_binary(var("x"), RLEQ, real(1.0)), "", env, false);
  on_both(F::make_unary(INT2REAL, var("x")), [&](const auto& g) {
    auto s = sort_of_term(g, env);
    ASSERT_TRUE(s.has_value());
    EXPECT_TRUE(s->is_real());
  });
  on_both(F::make_binary(var("x"), RADD, var("x")), [&](const auto& g) {
    EXPECT_FALSE(sort_of_term(g, env).has_value());
  });
}

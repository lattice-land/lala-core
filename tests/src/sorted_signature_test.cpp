// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/ast.hpp"
#include "builders.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

namespace {
  /** `var x:Z, var y:Z, var a:R, var r:R, var b:B, var s:S(Z), var t:S(Z)` and the formula `term`. */
  T with_decls(const T& term) {
    return conj({exists("x", S::Int), exists("y", S::Int), exists("a", S::Real), exists("r", S::Real), exists("b", S::Bool),
      exists(SymID("s"), S(S::Set, S(S::Int))), exists(SymID("t"), S(S::Set, S(S::Int))), term});
  }

  /** Run `check` on `term`. */
  template <class Check>
  void on(const T& term, Check check) {
    check(term);
  }

  void expect_sort(const T& term, S::Tag tag) {
    auto s = ta.sort(term);
    ASSERT_TRUE(s.has_value());
    EXPECT_EQ(s->tag, tag);
  }

  void expect_wellformed(const T& term) {
    WFDiagnostic<standard_allocator> diag;
    bool res = is_wellformed(ta, with_decls(term), VarEnv<standard_allocator>(), diag);
    if(!res) { diag.print(); }
    EXPECT_TRUE(res);
    // The formula held by an arena: the conjunction of its roots.
    Arena arena;
    set_roots(arena, with_decls(term));
    EXPECT_TRUE(is_wellformed(arena));
  }

  /** The diagnostic of the ill-formed formula `g` (a term of `test_arena()`, or an arena): its message, and the printed subformula. */
  template <class G>
  std::pair<std::string, std::string> diagnostic_of(const G& g, const VarEnv<standard_allocator>& env = VarEnv<standard_allocator>()) {
    WFDiagnostic<standard_allocator> diag;
    if constexpr(std::is_same_v<G, T>) {
      EXPECT_FALSE(is_wellformed(ta, g, env, diag));
    }
    else {
      EXPECT_FALSE(is_wellformed(g, env, diag));
    }
    ::testing::internal::CaptureStdout();
    diag.print();
    return {diag.message, ::testing::internal::GetCapturedStdout()};
  }

  /** `term` is ill-formed, and the diagnostic message contains `msg`; the formula held by an arena (whose roots are the conjuncts of `term`) gives the same diagnostic. */
  void expect_illformed(const T& term, const std::string& msg, const VarEnv<standard_allocator>& env = VarEnv<standard_allocator>(), bool decls = true) {
    T g = decls ? with_decls(term) : term;
    auto d1 = diagnostic_of(g, env);
    EXPECT_NE(d1.first.find(msg), std::string::npos) << "message: " << d1.first;
    Arena roots;
    set_roots(roots, g);
    auto d2 = diagnostic_of(roots, env);
    EXPECT_EQ(d1, d2);
  }

  /** `term` simplified by `eval`. */
  T evaluated(const T& term) {
    return eval(ta, term);
  }

  /** The negation of `term`, if any. */
  std::optional<T> negated(const T& term) {
    auto n = negate(test_arena(), term);
    if(!n.has_value()) {
      return {};
    }
    return *n;
  }
}

TEST(SortedSignature, SortFromSymbol) {
  expect_sort(binary(var("x"), sig::ZADD, var("y")), S::Int);
  expect_sort(binary(var("a"), sig::RADD, var("r")), S::Real);
  expect_sort(unary(sig::INT2REAL, var("x")), S::Real);
  expect_sort(unary(sig::FLOOR, var("a")), S::Int);
  expect_sort(unary(sig::BOOL2INT, var("b")), S::Int);
  expect_sort(unary(sig::INT2BOOL, var("x")), S::Bool);
  expect_sort(binary(var("x"), sig::ZLEQ, var("y")), S::Bool);
  expect_sort(binary(var("a"), sig::RLT, var("r")), S::Bool);
  expect_sort(binary(var("s"), sig::EQ, var("t")), S::Bool);
  expect_sort(unary(sig::CARD, var("s")), S::Int);
  expect_sort(binary(var("x"), sig::ZEMOD, var("y")), S::Int);
  expect_sort(unary(sig::RSIN, var("a")), S::Real);
  expect_sort(binary(var("x"), sig::AND, var("y")), S::Bool);
}

TEST(SortedSignature, SortFromArguments) {
  auto u = ta.sort(binary(set_z(1, 1), sig::UNION, set_z(2, 2)));
  ASSERT_TRUE(u.has_value());
  EXPECT_TRUE(*u == S(S::Set, S(S::Int)));
  EXPECT_FALSE(ta.sort(binary(var("s"), sig::UNION, var("t"))).has_value());
  expect_sort(app(sig::ITE, {var("c"), z(1), var("x")}), S::Int);
}

TEST(SortedSignature, SortUnchanged) {
  EXPECT_FALSE(ta.sort(var("x")).has_value());
  EXPECT_FALSE(ta.sort(app("search", {})).has_value());
  expect_sort(exists("x", S::Real), S::Real); // the sort of the quantified variable.
  expect_sort(z(1), S::Int);
  expect_sort(real(1.5), S::Real);
  expect_sort(boolean(true), S::Bool);
}

TEST(SortedSignature, EvalConversions) {
  EXPECT_TRUE(same_term(evaluated(unary(sig::BOOL2INT, boolean(true))), z(1)));
  EXPECT_TRUE(same_term(evaluated(unary(sig::BOOL2INT, boolean(false))), z(0)));
  EXPECT_TRUE(same_term(evaluated(unary(sig::INT2BOOL, z(0))), boolean(false)));
  EXPECT_TRUE(same_term(evaluated(unary(sig::INT2BOOL, z(-3))), boolean(true)));
  EXPECT_TRUE(same_term(evaluated(binary(z(2), sig::ZADD, z(3))), z(5)));
}

TEST(SortedSignature, Negation) {
  auto term = negated(binary(var("x"), sig::ZLEQ, var("y")));
  ASSERT_TRUE(term.has_value());
  EXPECT_EQ(ta.op(*term), sig::ZGT);
  auto g = negated(binary(var("a"), sig::REQ, var("r")));
  ASSERT_TRUE(g.has_value());
  EXPECT_EQ(ta.op((*g)), sig::RNEQ);
  auto h = negated(binary(var("s"), sig::LT, var("t")));
  ASSERT_TRUE(h.has_value());
  EXPECT_EQ(ta.op((*h)), sig::GEQ);
}

namespace {
  /** The ternary form of `term` (with the declarations `var a:B, var b:B`) contains the unary constraints `expected`, and no reified constraint. */
  void expect_unary_ternary_form(const T& term, const std::vector<T>& expected) {
    Arena t;
    set_roots(t, conj({exists("a", S::Bool), exists("b", S::Bool), term}));
    ternarize(t);
    for(Term root : t.roots()) {
      EXPECT_FALSE(num_vars(t, root) > 1) << "reified constraint in the ternary form";
    }
    for(const auto& e : expected) {
      bool found = false;
      for(Term root : t.roots()) {
        found |= t.equal(root, ta, e);
      }
      EXPECT_TRUE(found);
    }
  }

  T var_eq(const char* name, int v) { return binary(var(name), sig::ZEQ, z(v)); }
}

TEST(SortedSignature, TernarizeBooleanToplevel) {
  // `bool2int(b)` at toplevel is not well-formed, but the ternary form is a lower-level language where Booleans are integers.
  expect_unary_ternary_form(unary(sig::BOOL2INT, var("b")), {var_eq("b", 1)});
  expect_unary_ternary_form(var("b"), {var_eq("b", 1)});
  expect_unary_ternary_form(unary(sig::NOT, var("b")), {var_eq("b", 0)});
  // `bool_lt(a, b)` in FlatZinc is `not a /\ b`.
  expect_unary_ternary_form(binary(unary(sig::NOT, var("a")), sig::AND, var("b")), {var_eq("a", 0), var_eq("b", 1)});
  // An integer variable at toplevel holds when it is different from 0 (reified, as `x != 0` is not an interval).
  Arena t;
  set_roots(t, binary(exists("x", S::Int), sig::AND, var("x")));
  ternarize(t);
  bool reified = false;
  for(Term root : t.roots()) {
    reified |= num_vars(t, root) > 1;
  }
  EXPECT_TRUE(reified);
}

TEST(SortedSignature, EqualityOfSort) {
  EXPECT_EQ(eq_of_sort(S(S::Bool)), sig::EQUIV);
  EXPECT_EQ(eq_of_sort(S(S::Int)), sig::ZEQ);
  EXPECT_EQ(eq_of_sort(S(S::Real)), sig::REQ);
  EXPECT_EQ(eq_of_sort(S(S::Set, S(S::Int))), sig::EQ);
  EXPECT_EQ(eq_of_result(sig::ZADD), sig::ZEQ);
  EXPECT_EQ(eq_of_result(sig::RADD), sig::REQ);
  EXPECT_EQ(eq_of_result(sig::ZLEQ), sig::EQUIV);
  EXPECT_EQ(eq_of_result(sig::UNION), sig::EQ); // the result sort depends on the arguments.
  EXPECT_EQ(eq_of_value(ta, z(1)), sig::ZEQ);
  EXPECT_EQ(eq_of_value(ta, real(1.5)), sig::REQ);
  EXPECT_EQ(eq_of_value(ta, boolean(true)), sig::EQUIV);
  EXPECT_EQ(eq_of_value(ta, set_z(1, 2)), sig::EQ);
  EXPECT_EQ(eq_of_decl(ta, exists("b", S::Bool)), sig::EQUIV);
  EXPECT_EQ(eq_of_decl(ta, binary(exists("x", S::Int), sig::AND, var("x"))), sig::ZEQ);
  EXPECT_EQ(eq_of_decl(ta, var("x")), sig::EQ);
}

TEST(SortedSignature, InstantiateOp) {
  // Constants.
  EXPECT_EQ(instantiate_op(ta, sig::GEQ, z(1)), sig::ZGEQ);
  EXPECT_EQ(instantiate_op(ta, sig::LT, real(1.5)), sig::RLT);
  EXPECT_EQ(instantiate_op(ta, sig::EQ, boolean(true)), sig::ZEQ);
  // Sets keep the polymorphic comparison (lexicographic order).
  EXPECT_EQ(instantiate_op(ta, sig::LEQ, set_z(1, 2)), sig::LEQ);
  EXPECT_EQ(instantiate_op(ta, sig::EQ, set_z(1, 2)), sig::EQ);
  EXPECT_EQ(instantiate_op(ta, sig::GEQ, binary(set_z(1, 1), sig::UNION, set_z(2, 2))), sig::GEQ);
  // The sort of an application comes from its head symbol.
  EXPECT_EQ(instantiate_op(ta, sig::NEQ, binary(var("x"), sig::ZADD, var("y"))), sig::ZNEQ);
  EXPECT_EQ(instantiate_op(ta, sig::GT, binary(var("a"), sig::RADD, var("r"))), sig::RGT);
  EXPECT_EQ(instantiate_op(ta, sig::LEQ, unary(sig::INT2REAL, var("x"))), sig::RLEQ);
  // Without an environment, the sort of a variable is unknown: integers by default.
  EXPECT_EQ(instantiate_op(ta, sig::EQ, var("x")), sig::ZEQ);
}

TEST(SortedSignature, WellFormed) {
  // Integers.
  expect_wellformed(binary(binary(var("x"), sig::ZADD, z(1)), sig::ZLEQ, var("y")));
  expect_wellformed(binary(binary(var("x"), sig::ZEMOD, var("y")), sig::ZEQ, z(0)));
  // Real numbers and conversions.
  expect_wellformed(binary(binary(unary(sig::INT2REAL, var("x")), sig::RADD, var("r")), sig::REQ, real(2.5)));
  expect_wellformed(binary(unary(sig::FLOOR, var("a")), sig::ZEQ, var("x")));
  expect_wellformed(binary(unary(sig::RSQRT, var("a")), sig::RLEQ, binary(var("r"), sig::RNROOT, z(3))));
  // Reification: the Boolean is converted to an integer.
  expect_wellformed(binary(
    binary(unary(sig::BOOL2INT, binary(var("x"), sig::ZGT, z(4))), sig::ZADD, unary(sig::BOOL2INT, var("b"))),
    sig::ZNEQ, z(2)));
  expect_wellformed(binary(var("b"), sig::EQUIV, binary(var("x"), sig::ZLEQ, var("y"))));
  expect_wellformed(binary(unary(sig::INT2BOOL, var("x")), sig::AND, var("b")));
  // Sets and polymorphic comparisons.
  expect_wellformed(binary(var("s"), sig::EQ, var("t")));
  expect_wellformed(binary(var("s"), sig::LEQ, binary(var("t"), sig::UNION, set_z(1, 3))));
  expect_wellformed(binary(var("s"), sig::SUBSETEQ, empty_set()));
  expect_wellformed(binary(var("x"), sig::IN, set_z(0, 5)));
  expect_wellformed(binary(unary(sig::CARD, var("s")), sig::ZLEQ, z(2)));
  expect_wellformed(binary(var("b"), sig::EQ, boolean(true)));
  // Objective and extended symbols.
  expect_wellformed(unary(sig::MINIMIZE, var("a")));
  expect_wellformed(app("search", {}));
}

TEST(SortedSignature, IllFormed) {
  expect_illformed(binary(var("x"), sig::RADD, var("r")), "int2real");
  expect_illformed(binary(var("z"), sig::ZLEQ, z(1)), "Undeclared variable `z`");
  expect_illformed(binary(var("a"), sig::ZLEQ, var("r")), "floor");
  expect_illformed(binary(var("b"), sig::ZADD, var("x")), "bool2int");
  expect_illformed(binary(var("x"), sig::AND, var("b")), "int2bool");
  expect_illformed(binary(var("s"), sig::EQ, var("x")), "same sort");
  expect_illformed(unary(sig::ZLEQ, var("x")), "expects 2 argument(s)");
  expect_illformed(binary(var("x"), sig::IN, set_of({z(1), z(2), real(1.5), real(2.5)})), "same sort");
  expect_illformed(binary(var("a"), sig::IN, set_z(0, 1)), "`in` expects an element of sort Int");
  expect_illformed(unary(sig::MAXIMIZE, var("s")), "Int or Real");
  // A formula has the sort Bool, also at toplevel: an integer term is not a formula.
  expect_illformed(unary(sig::BOOL2INT, var("b")), "`and` expects an argument of sort Bool");
  {
    WFDiagnostic<standard_allocator> d;
    EXPECT_FALSE(is_wellformed(ta, unary(sig::BOOL2INT, boolean(true)), VarEnv<standard_allocator>(), d));
    EXPECT_NE(d.message.find("A formula must have the sort Bool, but this term has sort Int (use `int2bool`"), std::string::npos) << "message: " << d.message;
    EXPECT_FALSE(is_wellformed(ta, binary(exists("x", S::Int), sig::AND, var("x"))));
    EXPECT_FALSE(is_wellformed(ta, z(1)));
    EXPECT_FALSE(is_wellformed(ta, real(1.5)));
    EXPECT_TRUE(is_wellformed(ta, boolean(true)));
  }
  expect_illformed(unary(sig::BOOL2INT, boolean(true)), "A formula must have the sort Bool, but this term has sort Int (use `int2bool`", VarEnv<standard_allocator>(), false);
  // Among several conjuncts (or roots), an integer term is reported as an argument of the toplevel conjunction.
  // (`with_decls` adds 7 declarations before them.)
  expect_illformed(binary(unary(sig::BOOL2INT, var("b")), sig::AND, binary(var("x"), sig::ZLEQ, z(1))), "`and` expects an argument of sort Bool, but argument 8 has sort Int");
  // Conflicting declarations.
  expect_illformed(binary(exists("x", S::Int), sig::AND, exists("x", S::Real)), "declared with the sorts", VarEnv<standard_allocator>(), false);
}

TEST(SortedSignature, Environment) {
  VarEnv<standard_allocator> env;
  env.extends_vars(0, SymID("x"), S(S::Int));
  EXPECT_TRUE(is_wellformed(ta, binary(var("x"), sig::ZLEQ, z(1)), env));
  EXPECT_FALSE(is_wellformed(ta, binary(var("x"), sig::RLEQ, real(1.0)), env));
  // A declaration conflicting with the environment.
  EXPECT_FALSE(is_wellformed(ta, exists("x", S::Bool), env));
  expect_illformed(exists("x", S::Bool), "declared", env, false);
  expect_illformed(binary(var("x"), sig::RLEQ, real(1.0)), "", env, false);
  on(unary(sig::INT2REAL, var("x")), [&](const auto& g) {
    auto s = sort_of_term(ta, g, env);
    ASSERT_TRUE(s.has_value());
    EXPECT_TRUE(s->is_real());
  });
  on(binary(var("x"), sig::RADD, var("x")), [&](const auto& g) {
    EXPECT_FALSE(sort_of_term(ta, g, env).has_value());
  });
}

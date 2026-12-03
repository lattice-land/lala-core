// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <type_traits>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/ast.hpp"
#include "builders.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

/* The read-only algorithms, on terms of a `FormulaArena` (built with the helpers of `builders.hpp`). */

namespace {
  /** Run `check` on `term`. */
  template <class Check>
  void on(const T& term, Check check) {
    check(term);
  }

  /** var x:Z, var y:Z, var b:B, x <= 5, y = x + 2, b <=> (x < y), maximize(y), search(input_order, indomain_min, x, y) */
  T model() {
    return conj({
      exists("x", S::Int),
      exists("y", S::Int),
      exists("b", S::Bool),
      binary(var("x"), sig::ZLEQ, z(5)),
      binary(var("y"), sig::ZEQ, binary(var("x"), sig::ZADD, z(2))),
      binary(var("b"), sig::EQUIV, binary(var("x"), sig::ZLT, var("y"))),
      unary(sig::MAXIMIZE, var("y")),
      app("search", {app("input_order", {}), app("indomain_min", {}), var("x"), var("y")})
    });
  }
}

TEST(Algorithm, Shapes) {
  on(binary(var("x"), sig::ZLEQ, z(5)), [](const auto& term) {
    EXPECT_TRUE(is_v_op_constant(ta, term, sig::ZLEQ));
    EXPECT_TRUE(is_v_op_z(ta, term, sig::ZLEQ));
    EXPECT_FALSE(is_v_op_z(ta, term, sig::ZLT));
    EXPECT_FALSE(is_var_equality(ta, term));
    EXPECT_TRUE(is_arithmetic_comparison(ta, term));
    EXPECT_TRUE(is_comparison(ta, term));
    EXPECT_FALSE(is_set_comparison(ta, term));
  });
  on(binary(var("x"), sig::ZLEQ, set_z(1, 2)), [](const auto& term) {
    EXPECT_TRUE(is_v_op_constant(ta, term, sig::ZLEQ));
    EXPECT_FALSE(is_v_op_z(ta, term, sig::ZLEQ));
  });
  on(binary(var("x"), sig::ZEQ, var("y")), [](const auto& term) { EXPECT_TRUE(is_var_equality(ta, term)); });
  on(binary(var("b"), sig::EQUIV, var("c")), [](const auto& term) { EXPECT_TRUE(is_var_equality(ta, term)); });
  on(binary(var("x"), sig::ZEQ, z(1)), [](const auto& term) { EXPECT_FALSE(is_var_equality(ta, term)); });
  on(binary(var("s"), sig::SUBSETEQ, var("t")), [](const auto& term) {
    EXPECT_TRUE(is_set_comparison(ta, term));
    EXPECT_TRUE(is_comparison(ta, term));
    EXPECT_FALSE(is_arithmetic_comparison(ta, term));
  });
  on(binary(var("x"), sig::ZADD, var("y")), [](const auto& term) {
    EXPECT_FALSE(is_comparison(ta, term));
    EXPECT_FALSE(is_v_op_constant(ta, term, sig::ZADD));
  });
  on(var("x"), [](const auto& term) { EXPECT_FALSE(is_comparison(ta, term)); });
}

TEST(Algorithm, Variables) {
  on(model(), [](const auto& term) {
    EXPECT_EQ(num_vars(ta, term), 3 + 1 + 2 + 3 + 1 + 2);  // 3 quantifiers, then the occurrences in each constraint, the objective and the strategy.
    EXPECT_EQ(num_quantified_vars(ta, term), 3);
    EXPECT_FALSE(has_one_var(ta, term));
    EXPECT_EQ(num_constraints(ta, term), 5);
    auto v = var_in(ta, term);
    ASSERT_TRUE(ta.is_exists(v));
    EXPECT_EQ(battery::get<0>(ta.exists(v)), SymID("x"));
  });
  on(binary(z(1), sig::ZLEQ, binary(var("y"), sig::ZADD, var("x"))), [](const auto& term) {
    auto v = var_in(ta, term);
    ASSERT_TRUE(v.is_var());
    EXPECT_EQ(v.var(), SymID("y"));
    EXPECT_EQ(num_vars(ta, term), 2);
    EXPECT_FALSE(has_one_var(ta, term));
  });
  on(binary(var("x"), sig::ZLEQ, z(5)), [](const auto& term) {
    EXPECT_TRUE(has_one_var(ta, term));
    EXPECT_EQ(num_constraints(ta, term), 1);
  });
  on(binary(z(1), sig::ZLEQ, z(2)), [](const auto& term) {
    EXPECT_EQ(num_vars(ta, term), 0);
    EXPECT_TRUE(ta.is_app(var_in(ta, term))); // No variable: the formula itself.
  });
  on(exists("x", S::Int), [](const auto& term) { EXPECT_EQ(num_constraints(ta, term), 0); });
}

TEST(Algorithm, ObjectiveAndExistentials) {
  on(model(), [](const auto& term) {
    auto m = find_maximize_var(ta, term);
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(*m, SymID("y"));
    auto e = find_existential_of(ta, term, SymID("b"));
    ASSERT_TRUE(e.has_value());
    EXPECT_EQ(battery::get<0>(*e), SymID("b"));
    EXPECT_TRUE(battery::get<1>(*e).is_bool());
    EXPECT_FALSE(find_existential_of(ta, term, SymID("absent")).has_value());
  });
  on(unary(sig::MINIMIZE, var("y")), [](const auto& term) { EXPECT_FALSE(find_maximize_var(ta, term).has_value()); });
}

TEST(Algorithm, Equalities) {
  on(exists("x", S::Int), [](const auto& term) { EXPECT_EQ(eq_of_decl(ta, term), sig::ZEQ); });
  on(exists("b", S::Bool), [](const auto& term) { EXPECT_EQ(eq_of_decl(ta, term), sig::EQUIV); });
  on(binary(exists("r", S::Real), sig::AND, binary(var("r"), sig::RLEQ, real(1.0, 1.0))),
    [](const auto& term) { EXPECT_EQ(eq_of_decl(ta, term), sig::REQ); });
  on(z(3), [](const auto& term) { EXPECT_EQ(eq_of_value(ta, term), sig::ZEQ); });
  on(boolean(true), [](const auto& term) { EXPECT_EQ(eq_of_value(ta, term), sig::EQUIV); });
  on(set_z(1, 3), [](const auto& term) {
    EXPECT_EQ(eq_of_value(ta, term), sig::EQ);
    EXPECT_EQ(instantiate_op(ta, sig::LEQ, term), sig::LEQ);
  });
  on(real(1.5, 1.5), [](const auto& term) { EXPECT_EQ(instantiate_op(ta, sig::LEQ, term), sig::RLEQ); });
  on(var("x"), [](const auto& term) { EXPECT_EQ(instantiate_op(ta, sig::NEQ, term), sig::ZNEQ); });
}

TEST(Algorithm, TernaryForm) {
  on(binary(var("x"), sig::ZEQ, binary(var("y"), sig::ZMUL, var("z"))), [](const auto& term) {
    EXPECT_TRUE(is_tnf(ta, term));
    EXPECT_TRUE(is_extended_ternary_form(ta, term));
    EXPECT_EQ(num_tcn_constraints(ta, term), 1);
  });
  on(binary(var("x"), sig::ZLEQ, z(4)), [](const auto& term) {
    EXPECT_FALSE(is_tnf(ta, term));
    EXPECT_TRUE(is_extended_ternary_form(ta, term));
    EXPECT_EQ(num_tcn_constraints(ta, term), 0);
  });
  on(binary(var("x"), sig::ZNEQ, z(4)), [](const auto& term) {
    EXPECT_FALSE(is_extended_ternary_form(ta, term));
  });
  // An extended symbol has the shape of a unary or ternary constraint, but its meaning is unknown.
  on(app("foo", {var("x"), z(4)}), [](const auto& term) {
    EXPECT_FALSE(is_extended_ternary_form(ta, term));
    EXPECT_EQ(num_tcn_constraints(ta, term), 0);
  });
  on(binary(var("x"), sig::ZEQ, app("foo", {var("y"), var("z")})), [](const auto& term) {
    EXPECT_FALSE(is_tnf(ta, term));
    EXPECT_FALSE(is_extended_ternary_form(ta, term));
  });
  on(var("__CONSTANT_m7"), [](const auto& term) {
    EXPECT_TRUE(is_constant_var(term));
    EXPECT_EQ(value_of_constant(term), -7);
  });
}

TEST(Algorithm, Statistics) {
  FormulaStatistics s = analyze_formula(ta, model());
  EXPECT_EQ(s.num_vars, 3);
  EXPECT_EQ(s.reified_predicates.at(sig::ZLT), 1);
  // The statistics of an arena are those of the conjunction of its roots.
  Arena arena;
  set_roots(arena, model());
  FormulaStatistics sa = analyze_formula(arena);
  EXPECT_EQ(s.num_cons, sa.num_cons);
  EXPECT_EQ(s.num_vars, sa.num_vars);
  EXPECT_EQ(s.ops, sa.ops);
  EXPECT_EQ(s.reified_predicates, sa.reified_predicates);
  EXPECT_EQ(s.vars_occurrences, sa.vars_occurrences);
  EXPECT_EQ(s.histogram_vars_degree, sa.histogram_vars_degree);
  EXPECT_EQ(s.histogram_contraints_degree, sa.histogram_contraints_degree);
}

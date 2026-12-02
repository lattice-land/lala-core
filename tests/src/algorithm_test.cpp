// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <type_traits>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/formula_arena.hpp"
#include "builders.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

/* The read-only algorithms, on terms of a `FormulaArena` (built with the helpers of `builders.hpp`). */

namespace {
  /** Run `check` on `f`. */
  template <class Check>
  void on(const T& f, Check check) {
    check(f);
  }

  /** var x:Z, var y:Z, var b:B, x <= 5, y = x + 2, b <=> (x < y), maximize(y), search(input_order, indomain_min, x, y) */
  T model() {
    return conj({
      exists("x", S::Int),
      exists("y", S::Int),
      exists("b", S::Bool),
      binary(var("x"), ZLEQ, z(5)),
      binary(var("y"), ZEQ, binary(var("x"), ZADD, z(2))),
      binary(var("b"), EQUIV, binary(var("x"), ZLT, var("y"))),
      unary(MAXIMIZE, var("y")),
      app("search", {app("input_order", {}), app("indomain_min", {}), var("x"), var("y")})
    });
  }
}

TEST(Algorithm, Shapes) {
  on(binary(var("x"), ZLEQ, z(5)), [](const auto& f) {
    EXPECT_TRUE(is_v_op_constant(f, ZLEQ));
    EXPECT_TRUE(is_v_op_z(f, ZLEQ));
    EXPECT_FALSE(is_v_op_z(f, ZLT));
    EXPECT_FALSE(is_var_equality(f));
    EXPECT_TRUE(is_arithmetic_comparison(f));
    EXPECT_TRUE(is_comparison(f));
    EXPECT_FALSE(is_set_comparison(f));
  });
  on(binary(var("x"), ZLEQ, set_z(1, 2)), [](const auto& f) {
    EXPECT_TRUE(is_v_op_constant(f, ZLEQ));
    EXPECT_FALSE(is_v_op_z(f, ZLEQ));
  });
  on(binary(var("x"), ZEQ, var("y")), [](const auto& f) { EXPECT_TRUE(is_var_equality(f)); });
  on(binary(var("b"), EQUIV, var("c")), [](const auto& f) { EXPECT_TRUE(is_var_equality(f)); });
  on(binary(var("x"), ZEQ, z(1)), [](const auto& f) { EXPECT_FALSE(is_var_equality(f)); });
  on(binary(var("s"), SUBSETEQ, var("t")), [](const auto& f) {
    EXPECT_TRUE(is_set_comparison(f));
    EXPECT_TRUE(is_comparison(f));
    EXPECT_FALSE(is_arithmetic_comparison(f));
  });
  on(binary(var("x"), ZADD, var("y")), [](const auto& f) {
    EXPECT_FALSE(is_comparison(f));
    EXPECT_FALSE(is_v_op_constant(f, ZADD));
  });
  on(var("x"), [](const auto& f) { EXPECT_FALSE(is_comparison(f)); });
}

TEST(Algorithm, Variables) {
  on(model(), [](const auto& f) {
    EXPECT_EQ(num_vars(f), 3 + 1 + 2 + 3 + 1 + 2);  // 3 quantifiers, then the occurrences in each constraint, the objective and the strategy.
    EXPECT_EQ(num_quantified_vars(f), 3);
    EXPECT_FALSE(has_one_var(f));
    EXPECT_EQ(num_constraints(f), 5);
    auto v = var_in(f);
    ASSERT_TRUE(v.is(T::E));
    EXPECT_EQ(battery::get<0>(v.exists()), SymID("x"));
  });
  on(binary(z(1), ZLEQ, binary(var("y"), ZADD, var("x"))), [](const auto& f) {
    auto v = var_in(f);
    ASSERT_TRUE(v.is(T::LV));
    EXPECT_EQ(v.lv(), SymID("y"));
    EXPECT_EQ(num_vars(f), 2);
    EXPECT_FALSE(has_one_var(f));
  });
  on(binary(var("x"), ZLEQ, z(5)), [](const auto& f) {
    EXPECT_TRUE(has_one_var(f));
    EXPECT_EQ(num_constraints(f), 1);
  });
  on(binary(z(1), ZLEQ, z(2)), [](const auto& f) {
    EXPECT_EQ(num_vars(f), 0);
    EXPECT_TRUE(var_in(f).is(T::Seq)); // No variable: the formula itself.
  });
  on(exists("x", S::Int), [](const auto& f) { EXPECT_EQ(num_constraints(f), 0); });
}

TEST(Algorithm, ObjectiveAndExistentials) {
  on(model(), [](const auto& f) {
    auto m = find_maximize_var(f);
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(*m, SymID("y"));
    auto e = find_existential_of(f, SymID("b"));
    ASSERT_TRUE(e.has_value());
    EXPECT_EQ(battery::get<0>(*e), SymID("b"));
    EXPECT_TRUE(battery::get<1>(*e).is_bool());
    EXPECT_FALSE(find_existential_of(f, SymID("absent")).has_value());
  });
  on(unary(MINIMIZE, var("y")), [](const auto& f) { EXPECT_FALSE(find_maximize_var(f).has_value()); });
}

TEST(Algorithm, Equalities) {
  on(exists("x", S::Int), [](const auto& f) { EXPECT_EQ(eq_of_decl(f), ZEQ); });
  on(exists("b", S::Bool), [](const auto& f) { EXPECT_EQ(eq_of_decl(f), EQUIV); });
  on(binary(exists("r", S::Real), AND, binary(var("r"), RLEQ, real(1.0, 1.0))),
    [](const auto& f) { EXPECT_EQ(eq_of_decl(f), REQ); });
  on(z(3), [](const auto& f) { EXPECT_EQ(eq_of_value(f), ZEQ); });
  on(boolean(true), [](const auto& f) { EXPECT_EQ(eq_of_value(f), EQUIV); });
  on(set_z(1, 3), [](const auto& f) {
    EXPECT_EQ(eq_of_value(f), EQ);
    EXPECT_EQ(instantiate_op(LEQ, f), LEQ);
  });
  on(real(1.5, 1.5), [](const auto& f) { EXPECT_EQ(instantiate_op(LEQ, f), RLEQ); });
  on(var("x"), [](const auto& f) { EXPECT_EQ(instantiate_op(NEQ, f), ZNEQ); });
}

TEST(Algorithm, TernaryForm) {
  on(binary(var("x"), ZEQ, binary(var("y"), ZMUL, var("z"))), [](const auto& f) {
    EXPECT_TRUE(is_tnf(f));
    EXPECT_TRUE(is_extended_ternary_form(f));
    EXPECT_EQ(num_tcn_constraints(f), 1);
  });
  on(binary(var("x"), ZLEQ, z(4)), [](const auto& f) {
    EXPECT_FALSE(is_tnf(f));
    EXPECT_TRUE(is_extended_ternary_form(f));
    EXPECT_EQ(num_tcn_constraints(f), 0);
  });
  on(binary(var("x"), ZNEQ, z(4)), [](const auto& f) {
    EXPECT_FALSE(is_extended_ternary_form(f));
  });
  // An extended symbol has the shape of a unary or ternary constraint, but its meaning is unknown.
  on(app("foo", {var("x"), z(4)}), [](const auto& f) {
    EXPECT_FALSE(is_extended_ternary_form(f));
    EXPECT_EQ(num_tcn_constraints(f), 0);
  });
  on(binary(var("x"), ZEQ, app("foo", {var("y"), var("z")})), [](const auto& f) {
    EXPECT_FALSE(is_tnf(f));
    EXPECT_FALSE(is_extended_ternary_form(f));
  });
  on(var("__CONSTANT_m7"), [](const auto& f) {
    EXPECT_TRUE(is_constant_var(f));
    EXPECT_EQ(value_of_constant(f), -7);
  });
}

TEST(Algorithm, Statistics) {
  FormulaStatistics s = analyze_formula(model());
  EXPECT_EQ(s.num_vars, 3);
  EXPECT_EQ(s.reified_predicates.at(ZLT), 1);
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

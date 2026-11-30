// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <type_traits>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/logic/formula_arena.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;
using S = Sort<standard_allocator>;
using Arena = FormulaArena<standard_allocator>;
using T = Term<standard_allocator>;

/* The read-only algorithms are templated on the formula: each test checks the same expectations on a `TFormula` and on the same formula as a `Term` of a `FormulaArena`. */

namespace {
  F var(const char* name) { return F::make_lvar(SymID(name)); }
  F exists(const char* name, S::Tag tag) { return F::make_exists(SymID(name), S(tag)); }
  F z(logic_int v) { return F::make_z(v); }
  F set_z(logic_int l, logic_int u) {
    logic_set<F> s(1);
    s[0] = battery::make_tuple(F::make_z(l), F::make_z(u));
    return F::make_set(std::move(s));
  }

  template <class Check>
  void on_both(const F& f, Check check) {
    check(f);
    Arena arena;
    Ref r = from_tformula(f, arena);
    check(T(arena, r));
  }

  /** The formula `G` of a generic lambda's argument. */
  template <class G>
  using formula_of = std::decay_t<G>;

  /** var x:Z, var y:Z, var b:B, x <= 5, y = x + 2, b <=> (x < y), maximize(y), search(input_order, indomain_min, x, y) */
  F model() {
    F::Sequence seq;
    seq.push_back(exists("x", S::Int));
    seq.push_back(exists("y", S::Int));
    seq.push_back(exists("b", S::Bool));
    seq.push_back(F::make_binary(var("x"), ZLEQ, z(5)));
    seq.push_back(F::make_binary(var("y"), ZEQ, F::make_binary(var("x"), ZADD, z(2))));
    seq.push_back(F::make_binary(var("b"), EQUIV, F::make_binary(var("x"), ZLT, var("y"))));
    seq.push_back(F::make_unary(MAXIMIZE, var("y")));
    seq.push_back(F::make_nary("search", F::Sequence({F::make_nary("input_order", F::Sequence()), F::make_nary("indomain_min", F::Sequence()), var("x"), var("y")})));
    return F::make_nary(AND, std::move(seq));
  }
}

TEST(Algorithm, Shapes) {
  on_both(F::make_binary(var("x"), ZLEQ, z(5)), [](const auto& f) {
    EXPECT_TRUE(is_v_op_constant(f, ZLEQ));
    EXPECT_TRUE(is_v_op_z(f, ZLEQ));
    EXPECT_FALSE(is_v_op_z(f, ZLT));
    EXPECT_FALSE(is_var_equality(f));
    EXPECT_TRUE(is_arithmetic_comparison(f));
    EXPECT_TRUE(is_comparison(f));
    EXPECT_FALSE(is_set_comparison(f));
  });
  on_both(F::make_binary(var("x"), ZLEQ, set_z(1, 2)), [](const auto& f) {
    EXPECT_TRUE(is_v_op_constant(f, ZLEQ));
    EXPECT_FALSE(is_v_op_z(f, ZLEQ));
  });
  on_both(F::make_binary(var("x"), ZEQ, var("y")), [](const auto& f) { EXPECT_TRUE(is_var_equality(f)); });
  on_both(F::make_binary(var("b"), EQUIV, var("c")), [](const auto& f) { EXPECT_TRUE(is_var_equality(f)); });
  on_both(F::make_binary(var("x"), ZEQ, z(1)), [](const auto& f) { EXPECT_FALSE(is_var_equality(f)); });
  on_both(F::make_binary(var("s"), SUBSETEQ, var("t")), [](const auto& f) {
    EXPECT_TRUE(is_set_comparison(f));
    EXPECT_TRUE(is_comparison(f));
    EXPECT_FALSE(is_arithmetic_comparison(f));
  });
  on_both(F::make_binary(var("x"), ZADD, var("y")), [](const auto& f) {
    EXPECT_FALSE(is_comparison(f));
    EXPECT_FALSE(is_v_op_constant(f, ZADD));
  });
  on_both(var("x"), [](const auto& f) { EXPECT_FALSE(is_comparison(f)); });
}

TEST(Algorithm, Variables) {
  on_both(model(), [](const auto& f) {
    using G = formula_of<decltype(f)>;
    EXPECT_EQ(num_vars(f), 3 + 1 + 2 + 3 + 1 + 2);  // 3 quantifiers, then the occurrences in each constraint, the objective and the strategy.
    EXPECT_EQ(num_quantified_vars(f), 3);
    EXPECT_FALSE(has_one_var(f));
    EXPECT_EQ(num_constraints(f), 5);
    auto v = var_in(f);
    ASSERT_TRUE(v.is(G::E));
    EXPECT_EQ(battery::get<0>(v.exists()), SymID("x"));
  });
  on_both(F::make_binary(z(1), ZLEQ, F::make_binary(var("y"), ZADD, var("x"))), [](const auto& f) {
    using G = formula_of<decltype(f)>;
    auto v = var_in(f);
    ASSERT_TRUE(v.is(G::LV));
    EXPECT_EQ(v.lv(), SymID("y"));
    EXPECT_EQ(num_vars(f), 2);
    EXPECT_FALSE(has_one_var(f));
  });
  on_both(F::make_binary(var("x"), ZLEQ, z(5)), [](const auto& f) {
    EXPECT_TRUE(has_one_var(f));
    EXPECT_EQ(num_constraints(f), 1);
  });
  on_both(F::make_binary(z(1), ZLEQ, z(2)), [](const auto& f) {
    using G = formula_of<decltype(f)>;
    EXPECT_EQ(num_vars(f), 0);
    EXPECT_TRUE(var_in(f).is(G::Seq)); // No variable: the formula itself.
  });
  on_both(exists("x", S::Int), [](const auto& f) { EXPECT_EQ(num_constraints(f), 0); });
}

TEST(Algorithm, ObjectiveAndExistentials) {
  on_both(model(), [](const auto& f) {
    auto m = find_maximize_var(f);
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(*m, SymID("y"));
    auto e = find_existential_of(f, SymID("b"));
    ASSERT_TRUE(e.has_value());
    EXPECT_EQ(battery::get<0>(*e), SymID("b"));
    EXPECT_TRUE(battery::get<1>(*e).is_bool());
    EXPECT_FALSE(find_existential_of(f, SymID("absent")).has_value());
  });
  on_both(F::make_unary(MINIMIZE, var("y")), [](const auto& f) { EXPECT_FALSE(find_maximize_var(f).has_value()); });
}

TEST(Algorithm, Equalities) {
  on_both(exists("x", S::Int), [](const auto& f) { EXPECT_EQ(eq_of_decl(f), ZEQ); });
  on_both(exists("b", S::Bool), [](const auto& f) { EXPECT_EQ(eq_of_decl(f), EQUIV); });
  on_both(F::make_binary(exists("r", S::Real), AND, F::make_binary(var("r"), RLEQ, F::make_real(1.0, 1.0))),
    [](const auto& f) { EXPECT_EQ(eq_of_decl(f), REQ); });
  on_both(z(3), [](const auto& f) { EXPECT_EQ(eq_of_value(f), ZEQ); });
  on_both(F::make_bool(true), [](const auto& f) { EXPECT_EQ(eq_of_value(f), EQUIV); });
  on_both(set_z(1, 3), [](const auto& f) {
    EXPECT_EQ(eq_of_value(f), EQ);
    EXPECT_EQ(instantiate_op(LEQ, f), LEQ);
  });
  on_both(F::make_real(1.5, 1.5), [](const auto& f) { EXPECT_EQ(instantiate_op(LEQ, f), RLEQ); });
  on_both(var("x"), [](const auto& f) { EXPECT_EQ(instantiate_op(NEQ, f), ZNEQ); });
}

TEST(Algorithm, TernaryForm) {
  on_both(F::make_binary(var("x"), ZEQ, F::make_binary(var("y"), ZMUL, var("z"))), [](const auto& f) {
    using G = formula_of<decltype(f)>;
    EXPECT_TRUE(is_tnf(f));
    EXPECT_TRUE((lala::impl::Ternarizer<G, VarEnv<standard_allocator>>::is_extended_ternary_form(f)));
    EXPECT_EQ(num_tcn_constraints(f), 1);
  });
  on_both(F::make_binary(var("x"), ZLEQ, z(4)), [](const auto& f) {
    using G = formula_of<decltype(f)>;
    EXPECT_FALSE(is_tnf(f));
    EXPECT_TRUE((lala::impl::Ternarizer<G, VarEnv<standard_allocator>>::is_extended_ternary_form(f)));
    EXPECT_EQ(num_tcn_constraints(f), 0);
  });
  on_both(F::make_binary(var("x"), ZNEQ, z(4)), [](const auto& f) {
    using G = formula_of<decltype(f)>;
    EXPECT_FALSE((lala::impl::Ternarizer<G, VarEnv<standard_allocator>>::is_extended_ternary_form(f)));
  });
  on_both(var("__CONSTANT_m7"), [](const auto& f) {
    EXPECT_TRUE(is_constant_var(f));
    EXPECT_EQ(value_of_constant(f), -7);
  });
}

TEST(Algorithm, Statistics) {
  // Both representations give the same statistics.
  FormulaStatistics s1 = analyze_formula(model());
  Arena arena;
  Ref r = from_tformula(model(), arena);
  FormulaStatistics s2 = analyze_formula(T(arena, r));
  EXPECT_EQ(s1.num_vars, 3);
  EXPECT_EQ(s1.num_cons, s2.num_cons);
  EXPECT_EQ(s1.num_vars, s2.num_vars);
  EXPECT_EQ(s1.ops, s2.ops);
  EXPECT_EQ(s1.reified_predicates, s2.reified_predicates);
  EXPECT_EQ(s1.vars_occurrences, s2.vars_occurrences);
  EXPECT_EQ(s1.histogram_vars_degree, s2.histogram_vars_degree);
  EXPECT_EQ(s1.histogram_contraints_degree, s2.histogram_contraints_degree);
  EXPECT_EQ(s1.reified_predicates.at(ZLT), 1);
}

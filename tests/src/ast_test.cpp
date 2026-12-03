// Copyright 2021 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "builders.hpp"

#include <optional>

using namespace lala;
using namespace lala::testing;
using namespace battery;

TEST(VarTest, MakeVar) {
  constexpr int n = 6;
  int types[n] = {0, 0, 1, 1, 13, (1 << 5) - 1};
  int var_ids[n] = {0, 1, 0, 1, 124, (1 << 26) - 1};
  for(int i = 0; i < n; ++i) {
    AVar v = AVar(types[i], var_ids[i]);
    EXPECT_EQ(v.aty(), types[i]);
    EXPECT_EQ(v.vid(), var_ids[i]);
  }
#ifdef DEBUG
  ASSERT_DEATH(AVar((1 << 5), 0), "");
  ASSERT_DEATH(AVar(0, (1 << 26)), "");
#endif
}

TEST(AST, NumVars) {
  auto var_x = SymID("x");
  T f1 = make_v_op_z(ta, var_x, sig::ZLEQ, 1);
  T f2 = make_v_op_z(ta, var_x, sig::ZLEQ, 0);
  T f3 = binary(f1, sig::AND, f2);
  EXPECT_EQ(num_vars(ta, f1), 1);
  EXPECT_EQ(num_vars(ta, f2), 1);
  EXPECT_EQ(num_vars(ta, f3), 2);
}

TEST(AST, MakeFlattensNestedSameSig) {
  T x = var("x");
  T y = var("y");
  T f1 = binary(x, sig::ZLEQ, z(10));
  T f2 = binary(x, sig::ZLEQ, y);
  T f3 = binary(x, sig::ZGEQ, z(0));
  // Nested conjunctions of an associative symbol are merged.
  T term = binary(f1, sig::AND, binary(f2, sig::AND, f3));
  ASSERT_TRUE(ta.is_app(term));
  EXPECT_EQ(ta.op(term), sig::AND);
  ASSERT_EQ(ta.arity(term), 3);
  EXPECT_TRUE(same_term(ta.child(term, 0), f1));
  EXPECT_TRUE(same_term(ta.child(term, 1), f2));
  EXPECT_TRUE(same_term(ta.child(term, 2), f3));
  // Unless flattening is disabled.
  T g = binary(f1, sig::AND, binary(f2, sig::AND, f3), false);
  ASSERT_EQ(ta.arity(g), 2);
  EXPECT_EQ(ta.op(ta.child(g, 1)), sig::AND);
  // A different symbol is not merged.
  T h = binary(f1, sig::AND, binary(f2, sig::OR, f3));
  ASSERT_EQ(ta.arity(h), 2);
  EXPECT_EQ(ta.op(ta.child(h, 1)), sig::OR);
  // A non-associative symbol is never merged.
  T k = binary(binary(x, sig::ZSUB, y), sig::ZSUB, y);
  ASSERT_EQ(ta.arity(k), 2);
  EXPECT_TRUE(ta.is_app(ta.child(k, 0)));
}

TEST(AST, EqualityIsStructural) {
  T x = var("x");
  T y = var("y");
  T term = binary(x, sig::ZLEQ, z(10));
  EXPECT_TRUE(same_term(term, binary(var("x"), sig::ZLEQ, z(10))));
  EXPECT_TRUE(!same_term(term, binary(y, sig::ZLEQ, z(10))));
  EXPECT_TRUE(!same_term(term, binary(x, sig::ZLT, z(10))));
  EXPECT_TRUE(!same_term(term, binary(x, sig::ZLEQ, z(11))));
  EXPECT_TRUE(same_term(exists("x", S::Int), exists("x", S::Int)));
  EXPECT_TRUE(!same_term(exists("x", S::Int), exists("x", S::Bool)));
}

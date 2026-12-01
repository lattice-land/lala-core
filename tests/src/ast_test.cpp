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
  T f1 = term(make_v_op_z(test_arena(), var_x, ZLEQ, 1));
  T f2 = term(make_v_op_z(test_arena(), var_x, ZLEQ, 0));
  T f3 = binary(f1, AND, f2);
  EXPECT_EQ(num_vars(f1), 1);
  EXPECT_EQ(num_vars(f2), 1);
  EXPECT_EQ(num_vars(f3), 2);
}

TEST(AST, MakeFlattensNestedSameSig) {
  T x = var("x");
  T y = var("y");
  T f1 = binary(x, ZLEQ, z(10));
  T f2 = binary(x, ZLEQ, y);
  T f3 = binary(x, ZGEQ, z(0));
  // Nested conjunctions of an associative symbol are merged.
  T f = binary(f1, AND, binary(f2, AND, f3));
  ASSERT_TRUE(f.is(T::Seq));
  EXPECT_EQ(f.sig(), AND);
  ASSERT_EQ(f.arity(), 3);
  EXPECT_TRUE(f.seq(0) == f1);
  EXPECT_TRUE(f.seq(1) == f2);
  EXPECT_TRUE(f.seq(2) == f3);
  // Unless flattening is disabled.
  T g = binary(f1, AND, binary(f2, AND, f3), false);
  ASSERT_EQ(g.arity(), 2);
  EXPECT_EQ(g.seq(1).sig(), AND);
  // A different symbol is not merged.
  T h = binary(f1, AND, binary(f2, OR, f3));
  ASSERT_EQ(h.arity(), 2);
  EXPECT_EQ(h.seq(1).sig(), OR);
  // A non-associative symbol is never merged.
  T k = binary(binary(x, ZSUB, y), ZSUB, y);
  ASSERT_EQ(k.arity(), 2);
  EXPECT_TRUE(k.seq(0).is(T::Seq));
}

TEST(AST, EqualityIsStructural) {
  T x = var("x");
  T y = var("y");
  T f = binary(x, ZLEQ, z(10));
  EXPECT_TRUE(f == binary(var("x"), ZLEQ, z(10)));
  EXPECT_TRUE(f != binary(y, ZLEQ, z(10)));
  EXPECT_TRUE(f != binary(x, ZLT, z(10)));
  EXPECT_TRUE(f != binary(x, ZLEQ, z(11)));
  EXPECT_TRUE(exists("x", S::Int) == exists("x", S::Int));
  EXPECT_TRUE(exists("x", S::Int) != exists("x", S::Bool));
}

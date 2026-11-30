// Copyright 2021 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"

#include <optional>

using namespace lala;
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
  using F = TFormula<standard_allocator>;
  auto var_x = SymID("x");
  auto f1 = make_v_op_z(var_x, ZLEQ, 1);
  auto f2 = make_v_op_z(var_x, ZLEQ, 0);
  auto f3 = F::make_binary(f1, AND, f2);
  EXPECT_EQ(num_vars(f1), 1);
  EXPECT_EQ(num_vars(f2), 1);
  EXPECT_EQ(num_vars(f3), 2);
}

TEST(AST, MakeNaryFlattensNestedSameSig) {
  using F = TFormula<standard_allocator>;
  auto x = F::make_lvar(SymID("x"));
  auto y = F::make_lvar(SymID("y"));
  auto f1 = F::make_binary(x, ZLEQ, F::make_z(10));
  auto f2 = F::make_binary(x, ZLEQ, y);
  auto f3 = F::make_binary(x, ZGEQ, F::make_z(0));
  // Nested conjunctions of an associative symbol are merged.
  auto f = F::make_binary(f1, AND, F::make_binary(f2, AND, f3));
  ASSERT_TRUE(f.is(F::Seq));
  EXPECT_EQ(f.sig(), AND);
  ASSERT_EQ(f.seq().size(), 3);
  EXPECT_EQ(f.seq(0), f1);
  EXPECT_EQ(f.seq(1), f2);
  EXPECT_EQ(f.seq(2), f3);
  // Unless flattening is disabled.
  auto g = F::make_binary(f1, AND, F::make_binary(f2, AND, f3), standard_allocator{}, false);
  ASSERT_EQ(g.seq().size(), 2);
  EXPECT_EQ(g.seq(1).sig(), AND);
  // A different symbol is not merged.
  auto h = F::make_binary(f1, AND, F::make_binary(f2, OR, f3));
  ASSERT_EQ(h.seq().size(), 2);
  EXPECT_EQ(h.seq(1).sig(), OR);
  // A non-associative symbol is never merged.
  auto k = F::make_binary(F::make_binary(x, ZSUB, y), ZSUB, y);
  ASSERT_EQ(k.seq().size(), 2);
  EXPECT_TRUE(k.seq(0).is(F::Seq));
}

TEST(AST, EqualityIsStructural) {
  using F = TFormula<standard_allocator>;
  auto x = F::make_lvar(SymID("x"));
  auto y = F::make_lvar(SymID("y"));
  auto f = F::make_binary(x, ZLEQ, F::make_z(10));
  EXPECT_EQ(f, F::make_binary(F::make_lvar(SymID("x")), ZLEQ, F::make_z(10)));
  EXPECT_NE(f, F::make_binary(y, ZLEQ, F::make_z(10)));
  EXPECT_NE(f, F::make_binary(x, ZLT, F::make_z(10)));
  EXPECT_NE(f, F::make_binary(x, ZLEQ, F::make_z(11)));
  EXPECT_EQ(F::make_exists(SymID("x"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
            F::make_exists(SymID("x"), Sort<standard_allocator>(Sort<standard_allocator>::Int)));
  EXPECT_NE(F::make_exists(SymID("x"), Sort<standard_allocator>(Sort<standard_allocator>::Int)),
            F::make_exists(SymID("x"), Sort<standard_allocator>(Sort<standard_allocator>::Bool)));
}

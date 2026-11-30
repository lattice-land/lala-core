// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <set>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;
using S = Sort<standard_allocator>;

namespace {
  F var(const char* name) { return F::make_lvar(SymID(name)); }
  F var(SymID x) { return F::make_lvar(x); }
  F exists(const char* name, S::Tag tag) { return F::make_exists(SymID(name), S(tag)); }
  F exists(SymID x, S::Tag tag) { return F::make_exists(x, S(tag)); }

  /** The symbols of the existential quantifiers of the conjunction `t`. */
  std::vector<SymID> declared(const F& t) {
    std::vector<SymID> res;
    for(int i = 0; i < t.seq().size(); ++i) {
      if(t.seq(i).is(F::E)) {
        res.push_back(battery::get<0>(t.seq(i).exists()));
      }
    }
    return res;
  }
}

/** The temporary variables introduced by the ternarization are anonymous: the only named symbols it creates are the constants `__CONSTANT_k`. */
TEST(Ternarize, TemporariesAreAnonymous) {
  // x = y + z * w + 5
  F::Sequence seq;
  for(const char* name : {"tz_x", "tz_y", "tz_z", "tz_w"}) {
    seq.push_back(exists(name, S::Int));
  }
  seq.push_back(F::make_binary(var("tz_x"), ZEQ,
    F::make_nary(ZADD, F::Sequence({var("tz_y"), F::make_binary(var("tz_z"), ZMUL, var("tz_w")), F::make_z(5)}))));
  F f = F::make_nary(AND, std::move(seq));
  size_t first_new_id = SymbolTable::instance().size();
  F t = ternarize(f);
  size_t end_id = SymbolTable::instance().size();
  ASSERT_GT(end_id, first_new_id);
  for(size_t id = first_new_id; id < end_id; ++id) {
    SymID s = SymID::from_id(static_cast<int>(id));
    if(s.is_named()) {
      EXPECT_TRUE(s.str().starts_with("__CONSTANT_")) << s.str();
    }
  }
  int anonymous = 0;
  for(SymID x : declared(t)) {
    anonymous += !x.is_named();
  }
  EXPECT_GE(anonymous, 2); // At least `z * w` and one partial sum.
  for(int i = 0; i < t.seq().size(); ++i) {
    EXPECT_TRUE((lala::impl::Ternarizer<F, VarEnv<standard_allocator>>::is_extended_ternary_form(t.seq(i))));
  }
}

TEST(Ternarize, ConstantVariables) {
  EXPECT_TRUE(is_constant_var(var("__CONSTANT_2")));
  EXPECT_EQ(value_of_constant(var("__CONSTANT_2")), 2);
  EXPECT_EQ(value_of_constant(var("__CONSTANT_m3")), -3);
  EXPECT_FALSE(is_constant_var(var("x")));
  EXPECT_FALSE(is_constant_var(var(SymID::fresh())));
  EXPECT_FALSE(is_constant_var(F::make_z(2)));
}

/** Ternarizing a formula that already contains anonymous temporaries (e.g. a formula ternarized before) introduces new, distinct ones. */
TEST(Ternarize, NoClashWithExistingTemporaries) {
  SymID t0 = SymID::fresh();
  F::Sequence seq;
  seq.push_back(exists(t0, S::Int));
  seq.push_back(exists("nc_x", S::Int));
  seq.push_back(exists("nc_y", S::Int));
  // t0 = x * y * (x + y)
  seq.push_back(F::make_binary(var(t0), ZEQ,
    F::make_nary(ZMUL, F::Sequence({var("nc_x"), var("nc_y"), F::make_binary(var("nc_x"), ZADD, var("nc_y"))}))));
  F t = ternarize(F::make_nary(AND, std::move(seq)));
  auto vars = declared(t);
  std::set<int> ids;
  for(SymID x : vars) {
    EXPECT_TRUE(ids.insert(x.id()).second) << "variable declared twice: " << x.to_string();
  }
  EXPECT_GT(vars.size(), 3);
  // Ternarizing again keeps the formula (it is already in ternary form) and declares no variable twice.
  F t2 = ternarize(t);
  std::set<int> ids2;
  for(SymID x : declared(t2)) {
    EXPECT_TRUE(ids2.insert(x.id()).second) << "variable declared twice: " << x.to_string();
  }
  EXPECT_EQ(ids, ids2);
}

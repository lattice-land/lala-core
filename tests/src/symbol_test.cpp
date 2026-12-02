// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <string>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "builders.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

TEST(SymID, Interning) {
  SymID x("symbol_test_x");
  EXPECT_EQ(x, SymID(std::string("symbol_test_x")));
  EXPECT_EQ(x, SymID(battery::string<standard_allocator>("symbol_test_x")));
  EXPECT_NE(x, SymID("symbol_test_y"));
  EXPECT_STREQ(x.data(), "symbol_test_x");
  EXPECT_EQ(x.str(), "symbol_test_x");
  EXPECT_TRUE(x.is_valid());
  EXPECT_FALSE(SymID().is_valid());
}

TEST(SymID, FindDoesNotIntern) {
  size_t n = SymbolTable::instance().size();
  EXPECT_FALSE(SymID::find("symbol_test_never_interned").has_value());
  EXPECT_EQ(SymbolTable::instance().size(), n);
  SymID z("symbol_test_z");
  auto found = SymID::find("symbol_test_z");
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(*found, z);
}

TEST(SymID, MapKey) {
  std::unordered_map<SymID, int> m;
  m[SymID("symbol_test_k1")] = 1;
  m[SymID("symbol_test_k2")] = 2;
  m[SymID("symbol_test_k1")] += 10;
  EXPECT_EQ(m.size(), 2);
  EXPECT_EQ(m.at(SymID("symbol_test_k1")), 11);
  EXPECT_EQ(m.at(SymID("symbol_test_k2")), 2);
  EXPECT_FALSE(m.contains(SymID("symbol_test_k3")));
}

TEST(SymID, NamesAreStable) {
  // The name returned by `data()` stays valid when the table grows and is rehashed.
  SymID a("symbol_test_a");
  const char* name = a.data();
  for(int i = 0; i < 100000; ++i) {
    SymID("symbol_test_many_" + std::to_string(i));
  }
  EXPECT_EQ(name, a.data());
  EXPECT_STREQ(name, "symbol_test_a");
  EXPECT_STREQ(SymID("symbol_test_many_99999").data(), "symbol_test_many_99999");
}

TEST(SymID, FormulasAndEnvironments) {
  // Formulas built separately share the symbols of their variables.
  T f1 = binary(var(SymID("symbol_test_v")), sig::ZLEQ, z(1));
  T f2 = binary(var(SymID(std::string("symbol_test_v"))), sig::ZLEQ, z(1));
  EXPECT_TRUE(same_term(f1, f2));
  EXPECT_TRUE(!same_term(f1, binary(var("symbol_test_w"), sig::ZLEQ, z(1))));

  VarEnv<standard_allocator> env;
  AVar v = env.extends_vars(0, SymID("symbol_test_v"), S(S::Int));
  ASSERT_TRUE(env.variable_of(ta.child(f1, 0).var()).has_value());
  EXPECT_EQ(env.name_of(v), ta.child(f2, 0).var());
  EXPECT_TRUE(env.contains("symbol_test_v"));
  EXPECT_FALSE(env.contains("symbol_test_absent"));

  // `restore` removes the variables added after the snapshot from the index.
  auto snap = env.snapshot();
  env.extends_vars(0, SymID("symbol_test_w"), S(S::Int));
  EXPECT_TRUE(env.contains(SymID("symbol_test_w")));
  env.restore(snap);
  EXPECT_FALSE(env.contains(SymID("symbol_test_w")));
  EXPECT_TRUE(env.contains(SymID("symbol_test_v")));

  // A copy of the environment finds the same variables.
  VarEnv<standard_allocator> env2(env);
  ASSERT_TRUE(env2.variable_of(SymID("symbol_test_v")).has_value());
  EXPECT_EQ(env2.variable_of(SymID("symbol_test_v"))->get().avars[0], v);
}

TEST(SymID, AnonymousSymbols) {
  auto& table = SymbolTable::instance();
  size_t named_before = table.num_named();
  SymID a = SymID::fresh();
  SymID n("symbol_test_after_fresh");
  SymID b = SymID::fresh();
  // Identifiers are dense and increasing, named and anonymous symbols interleaved.
  EXPECT_EQ(n.id(), a.id() + 1);
  EXPECT_EQ(b.id(), n.id() + 1);
  EXPECT_EQ(table.size(), static_cast<size_t>(b.id()) + 1);
  // Anonymous symbols are not stored among the named ones.
  EXPECT_EQ(table.num_named(), named_before + 1);
  EXPECT_TRUE(a.is_valid());
  EXPECT_FALSE(a.is_named());
  EXPECT_TRUE(n.is_named());
  EXPECT_NE(a, b);
  EXPECT_EQ(a.to_string(), "_" + std::to_string(a.id()));
  EXPECT_EQ(n.to_string(), "symbol_test_after_fresh");
  EXPECT_FALSE(SymID::find(a.to_string().c_str()).has_value());
  EXPECT_FALSE(SymID().is_named());
  EXPECT_EQ(SymID().to_string(), "<invalid symbol>");
  // A named symbol interned after many anonymous ones is still found by name and by identifier.
  for(int i = 0; i < 1000; ++i) { SymID::fresh(); }
  SymID m("symbol_test_after_many_fresh");
  EXPECT_TRUE(m.is_named());
  EXPECT_EQ(m.str(), "symbol_test_after_many_fresh");
  EXPECT_EQ(*SymID::find("symbol_test_after_many_fresh"), m);
  EXPECT_EQ(n.str(), "symbol_test_after_fresh");
#ifdef DEBUG
  ASSERT_DEATH(a.str(), "");
#endif
}

TEST(SymID, AnonymousVariablesInEnvironments) {
  VarEnv<standard_allocator> env;
  SymID t = SymID::fresh();
  AVar v = env.extends_vars(0, t, S(S::Int));
  ASSERT_TRUE(env.variable_of(t).has_value());
  EXPECT_EQ(env.name_of(v), t);
  EXPECT_TRUE(env.contains(t));
  EXPECT_FALSE(env.contains(SymID::fresh()));
  // Printing an anonymous variable does not need a name.
  ::testing::internal::CaptureStdout();
  ta.print(var(t), true);
  EXPECT_EQ(::testing::internal::GetCapturedStdout(), "% " + t.to_string());
}

TEST(SymID, BuiltinIdentifiersAreReserved) {
  // The identifiers of the built-in symbols (the constants of `sig`) are reserved and anonymous.
  for(int i = 0; i < NUM_BUILTIN_SYMBOLS; ++i) {
    EXPECT_FALSE(SymbolTable::instance().is_named(i));
  }
  EXPECT_GE(SymID("symbol_test_first_named").id(), NUM_BUILTIN_SYMBOLS);
  EXPECT_GE(SymID::fresh().id(), NUM_BUILTIN_SYMBOLS);
  EXPECT_GE(SymbolTable::instance().size(), static_cast<size_t>(NUM_BUILTIN_SYMBOLS));
}

TEST(SymID, BatteryPrint) {
  // A built-in symbol is printed with its notation, any other symbol with its name.
  auto printed = [](SymID s) {
    ::testing::internal::CaptureStdout();
    battery::print(s);
    return ::testing::internal::GetCapturedStdout();
  };
  EXPECT_EQ(printed(sig::ZADD), "+");
  EXPECT_EQ(printed(sig::AND), string_of_sig(sig::AND));
  EXPECT_EQ(printed(SymID("symbol_test_printed")), "symbol_test_printed");
  SymID t = SymID::fresh();
  EXPECT_EQ(printed(t), t.to_string());
}

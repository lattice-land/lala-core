// Copyright 2023 Pierre Talbot

#ifndef LALA_CORE_SIMPLIFIER_HPP
#define LALA_CORE_SIMPLIFIER_HPP

#include "logic/logic.hpp"
#include "logic/ternarize.hpp"
#include "lala/ub.hpp"
#include "abstract_deps.hpp"
#include "battery/dynamic_bitset.hpp"

namespace lala {

struct SimplifierStats {
  int current_iteration;
  std::vector<size_t> eliminated_equality_constraints_;
  std::vector<size_t> eliminated_constraints_by_as_;
  std::vector<size_t> eliminated_entailed_constraints_;
  std::vector<std::vector<size_t>> eliminated_constraints_by_icse_;
  std::vector<size_t> eliminated_useless_variables_;

  SimplifierStats()
    : current_iteration(-1)
  {}

  void prepare_next_iteration() {
    current_iteration++;
    eliminated_equality_constraints_.push_back(0);
    eliminated_constraints_by_as_.push_back(0);
    eliminated_entailed_constraints_.push_back(0);
    eliminated_constraints_by_icse_.emplace_back();
    eliminated_useless_variables_.push_back(0);
  }

  auto& eliminated_equality_constraints() { return eliminated_equality_constraints_[current_iteration]; }
  auto& eliminated_constraints_by_as() { return eliminated_constraints_by_as_[current_iteration]; }
  auto& eliminated_entailed_constraints() { return eliminated_entailed_constraints_[current_iteration]; }
  auto& eliminated_constraints_by_icse() { return eliminated_constraints_by_icse_[current_iteration]; }
  auto& eliminated_useless_variables() { return eliminated_useless_variables_[current_iteration]; }
};

/** This abstract domain works at the level of logical formulas.
 * It deduces the formula by performing a number of simplifications w.r.t. an underlying abstract domain including:
 *  1. Removing assigned variables.
 *  2. Removing unused variables.
 *  3. Removing entailed formulas.
 *  4. Removing variable equality by tracking equivalence classes.
 *
 * The simplified formula is written in place in the arena by calling `deinterpret(arena, substitute)`.
 * Given a solution to the simplified formula, the value of the variables deleted can be obtained by calling `print_variable()`.
 */
template<class A, class Allocator>
class Simplifier {
public:
  using allocator_type = Allocator;
  using sub_type = A;
  using sub_allocator_type = typename sub_type::allocator_type;
  using universe_type = typename sub_type::universe_type;
  using memory_type = typename universe_type::memory_type;
  using this_type = Simplifier<sub_type, allocator_type>;

  constexpr static const char* name = "Simplifier";

  template<class A2, class Alloc2>
  friend class Simplifier;

private:
  /** The abstract type of the variables of the underlying store, in `env`. */
  AType store_aty;
  abstract_ptr<sub_type> sub;
  // We keep a copy of the variable environment in which the formula has been initially interpreted.
  // This is necessary to project the variables and ask constraints in the subdomain during deduction.
  VarEnv<allocator_type> env;
  // eliminated_variables[i] is `true` when the variable `i` can be removed because it does not occur in any constraint.
  battery::dynamic_bitset<memory_type, allocator_type> eliminated_variables;
  // eliminated_formulas[i] is `true` when the formula `i` is entailed.
  battery::dynamic_bitset<memory_type, allocator_type> eliminated_formulas;
  // `equivalence_classes[i]` contains the index of the representative variable in the equivalence class of the variable `i`.
  battery::vector<UB<int, memory_type>, allocator_type> equivalence_classes;
  // `constants[i]` contains the universe value of the representative variables `i`, aggregated by meet on the values of all variables in the equivalence class.
  battery::vector<universe_type, allocator_type> constants;

public:
  CUDA Simplifier(AType store_aty
    , abstract_ptr<sub_type> sub
    , const allocator_type& alloc = allocator_type())
   : store_aty(store_aty), sub(sub), env(alloc)
   , eliminated_variables(alloc), eliminated_formulas(alloc)
   , equivalence_classes(alloc), constants(alloc)
  {}

  CUDA Simplifier(this_type&& other)
    : store_aty(other.store_aty), sub(std::move(other.sub)), env(other.env)
    , eliminated_variables(std::move(other.eliminated_variables)), eliminated_formulas(std::move(other.eliminated_formulas))
    , equivalence_classes(std::move(other.equivalence_classes)), constants(std::move(other.constants))
  {}

  struct light_copy_tag {};

  // This return a light copy of `other`, basically just keeping the equivalence classes and the environment to be able to print solutions and call `representative`.
  template<class A2, class Alloc2>
  CUDA Simplifier(const Simplifier<A2, Alloc2>& other, light_copy_tag tag, abstract_ptr<sub_type> sub, const allocator_type& alloc = allocator_type())
   : store_aty(other.store_aty)
   , sub(sub)
   , env(other.env, alloc)
   , equivalence_classes(other.equivalence_classes, alloc)
   , constants(other.constants, alloc)
  {}

  CUDA allocator_type get_allocator() const {
    return constants.get_allocator();
  }

  /** @parallel @order-preserving @increasing  */
  CUDA bool is_bot() const {
    return sub->is_bot();
  }

  /** Returns the number of variables currently represented by this abstract element. */
  CUDA size_t vars() const {
    return equivalence_classes.size();
  }
public:

  CUDA void initialize(int num_vars, int num_cons) {
    eliminated_variables.resize(num_vars);
    eliminated_variables.reset();
    eliminated_formulas.resize(num_cons);
    eliminated_formulas.reset();
    constants.resize(num_vars);
    for(int i = 0; i < constants.size(); ++i) {
      constants[i].join_top();
    }
    equivalence_classes.resize(num_vars);
    for(int i = 0; i < equivalence_classes.size(); ++i) {
      equivalence_classes[i] = i;
    }
  }

  /** We initialize the equivalence classes and var/cons elimination masks.
   * Further, we eliminate all constraints in `tnf` that are not in TNF.
   * (It is the existential quantifiers and unary constraints that are re-generated from the underlying store later.)
   */
  /** `tnf` are terms of `arena`. */
  template <class Alloc2>
  CUDA void initialize_tnf(int num_vars, const FormulaArena<Alloc2>& arena, battery::span<const Term> tnf) {
    initialize(num_vars, tnf.size());
    int z = 0;
    for(int i = 0; i < tnf.size(); ++i) {
      if(!is_tnf(arena, tnf[i])) {
        ++z;
        eliminate(eliminated_formulas, i);
      }
    }
  }

public:

  /** The variable of the store of `term`, a variable occurrence (immediate: no arena is needed). */
  CUDA AVar var_of(Term term) const {
    assert(term.is_var());
    assert(env.variable_of(term.var()).has_value());
    assert(env.variable_of(term.var())->get().avar_of(store_aty).has_value());
    return env.variable_of(term.var())->get().avar_of(store_aty).value();
  }

public:
  /** Print the abstract universe of `vname` taking into account simplifications (representative variable and constant).
  */
  template <class Abs, class Env>
  CUDA void print_variable(SymID vname, const Env& benv, const Abs& b) const {
    assert(env.variable_of(vname).has_value());
    const auto& local_var = env.variable_of(vname)->get();
    assert(local_var.avar_of(store_aty).has_value());
    int rep = equivalence_classes[local_var.avar_of(store_aty)->vid()];
    const auto& rep_name = env.name_of(AVar{store_aty, rep});
    auto benv_variable = benv.variable_of(rep_name);
    if(benv_variable.has_value()) {
      assert(benv_variable->get().avar_of(store_aty).has_value());
      benv_variable->get().sort.print_value(b.project(benv_variable->get().avar_of(store_aty)->vid()));
    }
    else {
      local_var.sort.print_value(constants[rep]);
    }
  }

  template <class Abs, class Env>
  CUDA void print_interval(SymID vname, const Env& benv, const Abs& b) const {
    assert(env.variable_of(vname).has_value());
    const auto& local_var = env.variable_of(vname)->get();
    assert(local_var.avar_of(store_aty).has_value());
    int rep = equivalence_classes[local_var.avar_of(store_aty)->vid()];
    const auto& rep_name = env.name_of(AVar{store_aty, rep});
    auto benv_variable = benv.variable_of(rep_name);
    if(benv_variable.has_value()) {
      assert(benv_variable->get().avar_of(store_aty).has_value());
      benv_variable->get().sort.print_interval(b.project(benv_variable->get().avar_of(store_aty)->vid()));
    }
    else {
      local_var.sort.print_interval(constants[rep]);
    }
  }

private:
  /** \return `true` if mask[i] was changed. */
  CUDA UB<bool> eliminate(battery::dynamic_bitset<memory_type, allocator_type>& mask, size_t i) {
    if(!mask.test(i)) {
      mask.set(i, true);
      return true;
    }
    return false;
  }

  CUDA UB<bool> eliminate(battery::dynamic_bitset<memory_type, allocator_type>& mask, size_t i, size_t& eliminated_constraints) {
    if(eliminate(mask, i)) {
      ++eliminated_constraints;
      return true;
    }
    return false;
  }

public:
  template <class Env>
  CUDA void init_env(const Env& env) {
    this->env = env;
  }

private:
  CUDA UB<bool> replace_by_equivalence(AVar x, AVar y, int i, size_t& eliminated_constraints) {
    return replace_by_equivalence(x.vid(), y.vid(), i, eliminated_constraints);
  }

  CUDA UB<bool> replace_by_equivalence(int x, int y, int i, size_t& eliminated_constraints) {
    merge(x, y);
    return eliminate(eliminated_formulas, i, eliminated_constraints);
  }

public:
  /** I-CSE algorithm.
   * For each pair of TNF constraints `x = y op z` and `x' = y' op' z'`, whenever `[y'] = [y]`, `op = op'` and `[z] = [z']`, we add the equivalence `x = x'` and eliminate the second constraint.
   * Note that [x] represents the equivalence class of `x`.
   * To avoid an algorithm running in O(n^2), we use a hash map to detect syntactical equivalence between `y op z` and `y' op z'`.
   * The operands of a commutative operator are ordered, so `y op z` and `z op y` have the same key.
   *
   * This algorithm is applied until a fixpoint is reached.
   * \return If any change has been made.
   */
  template <class Alloc2>
  CUDA bool i_cse(const FormulaArena<Alloc2>& arena, battery::span<const Term> tnf, SimplifierStats& stats) {
    // The key `(y, op, z)` of `y op z`, where `y` and `z` are representatives of their equivalence class.
    using key_type = std::tuple<int, SymID, int>;
    // The two variables are packed in 64 bits with the operator, and all the bits are mixed (finalizer of SplitMix64), so the bucket depends on every component.
    auto hash = [](const key_type& key) {
      uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(std::get<0>(key))) << 32) | static_cast<uint32_t>(std::get<2>(key));
      h ^= static_cast<uint64_t>(std::get<1>(key).id()) * 0x9e3779b97f4a7c15ull;
      h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
      h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
      return static_cast<size_t>(h ^ (h >> 31));
    };
    std::unordered_map<key_type, int, decltype(hash)> cs(tnf.size(), hash);
    bool has_changed = false;
    bool local_has_changed = true;
    while(local_has_changed) {
      size_t eliminated_constraints_by_icse = 0;
      local_has_changed = false;
      cs.clear();
      for(int i = 0; i < tnf.size(); ++i) {
        if(!eliminated_formulas.test(i)) {
          int x = find(var_of(arena.child(tnf[i], 0)).vid());
          int y = find(var_of(arena.child(tnf[i], 1, 0)).vid());
          int z = find(var_of(arena.child(tnf[i], 1, 1)).vid());
          SymID op = arena.op(arena.child(tnf[i], 1));
          if(is_commutative(op) && z < y) {
            std::swap(y, z);
          }
          auto p = cs.insert(std::make_pair(std::make_tuple(y, op, z), x));
          if(!p.second) { // `p.second` is false if we detect a collision.
            local_has_changed |= replace_by_equivalence(x, p.first->second, i, eliminated_constraints_by_icse);
            if(local_has_changed) {
              has_changed = true;
            }
          }
        }
      }
      stats.eliminated_constraints_by_icse().push_back(eliminated_constraints_by_icse);
    }
    return has_changed;
  }

  /** Perform algebraic simplification on the TNF of `arena`: its roots, at the positions given to `initialize_tnf`.
   * Two rewritings edit a constraint in place (its blocks are not shared): `x = y + y` into `x = y * 2`, and `x = min(x, y)` (resp. `max`) into `1 = (x <= y)` (resp. `1 = (y <= x)`). */
  template <class Alloc2>
  bool algebraic_simplify(FormulaArena<Alloc2>& arena, SimplifierStats& stats) {
    battery::span<const Term> tnf = arena.roots();
    constexpr universe_type ZERO(0,0);
    constexpr universe_type ONE(1,1);
    auto& vstore = *sub;
    size_t elim_cons = stats.eliminated_constraints_by_as();
    size_t elim_eq = stats.eliminated_equality_constraints();
    bool has_changed = false;
    for(int i = 0; i < tnf.size(); ++i) {
      if(!eliminated_formulas.test(i)) {
        int x = find(var_of(arena.child(tnf[i], 0)).vid());
        int y = find(var_of(arena.child(tnf[i], 1, 0)).vid());
        int z = find(var_of(arena.child(tnf[i], 1, 1)).vid());
        SymID sig = arena.op(arena.child(tnf[i], 1));
        bool x_is_c = vstore[x].lb() == vstore[x].ub();
        bool y_is_c = vstore[y].lb() == vstore[y].ub();
        bool z_is_c = vstore[z].lb() == vstore[z].ub();
        /** Put constants on the right side of the operator. */
        if(is_commutative(sig) && y_is_c) {
          std::swap(y, z);
        }
        switch(sig) {
          case sig::ZADD: {
            /** x = x + z -> z = 0 and  x = y + x -> y = 0 */
            if(x == y || x == z) {
              int y2 = x == y ? z : y;
              vstore.embed(y2, ZERO);
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            /** x = y + 0 -> x = y */
            else if(vstore[z] == ZERO) {
              replace_by_equivalence(x, y, i, stats.eliminated_constraints_by_as());
            }
            /** x = y + y -> x = y * 2 (if the constant 2 is a variable of the store) */
            else if(y == z) {
              auto two = constant_var(2);
              if(two.has_value()) {
                Term mul = arena.make(sig::ZMUL, {Term::var(env.name_of(AVar{store_aty, y})), *two});
                arena.children_mut(tnf[i])[1] = mul;
              }
            }
            break;
          }
          case sig::ZMUL: {
            /** x = x * k -> x = 0 (if k != 1), true otherwise. */
            if(x == y && z_is_c) {
              if(vstore[z] != ONE) {
                has_changed |= vstore.embed(x, ZERO);
              }
              else { /* true */ }
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            /** k = y * y -> y \in [-n,n] (if n * n = k), false (otherwise).
             * This is an over-approximation, thus we cannot eliminate the constraint. */
            else if(x_is_c && y == z) {
              // Over floating-point numbers, the store does not know that `y` is an integer: the constraint is kept as it is.
              if constexpr(over_integers) {
                auto n = battery::iroots_up(vstore[x].lb().load(), 2);
                if(n * n == vstore[x].lb()) {
                  has_changed |= vstore.embed(y, universe_type(-n, n));
                }
                else {
                  vstore.meet_bot(); // false because k is not a perfect square.
                }
              }
            }
            /** x = y * 1 */
            else if(vstore[z] == ONE) {
              replace_by_equivalence(x, y, i, stats.eliminated_constraints_by_as());
            }
            /** x = x * x */
            else if(x == y && y == z) {
              vstore.embed(x, universe_type(0,1));
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            break;
          }
          case sig::ZEDIV: {
            /** x = 1/x -> x \in {-1,1} (over-approximated so the constraint cannot not eliminated) */
            if(vstore[y] == ONE && x == z) {
              has_changed |= vstore.embed(x, universe_type(-1,1));
            }
            else if(vstore[y] == ZERO && x == z) {
              vstore.meet_bot();
            }
            else if(x_is_c && y == z) {
              if(vstore[x] != ONE) {
                vstore.meet_bot();
              }
              // Cannot eliminate the constraint as we must take into account that y != 0.
            }
            else if(vstore[z] == ONE) {
              replace_by_equivalence(x, y, i, stats.eliminated_constraints_by_as());
            }
            else if(x == y && y == z) {
              vstore.embed(x, ONE);
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            break;
          }
          case sig::ZEMOD: {
            /** x = x mod x -> x = 0 */
            if(x == y && y == z) {
              vstore.embed(x, ZERO);
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            /** x = x mod k -> x in [0, abs(k) - 1] */
            else if(x == y && z_is_c) {
              vstore.embed(x, universe_type(0, std::abs(vstore[z].lb()) - 1));
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            /** x = k mod x is always false. */
            else if(x == z && y_is_c) {
              vstore.meet_bot();
            }
            /** 0 = x mod x is always true. */
            else if(y == z && vstore[x] == ZERO) {
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            break;
          }
          case sig::ZMIN:
          case sig::ZMAX: {
            /** x = min/max(y, y) -> x = y */
            if(y == z) {
              replace_by_equivalence(x, y, i, stats.eliminated_constraints_by_as());
            }
            /** x = min(x, y) -> 1 = (x <= y)  */
            /** x = max(x, y) -> 1 = (y <= x)  */
            /** (if the constant 1 is a variable of the store) */
            else if((x == y || x == z) && constant_var(1).has_value()) {
              int y2 = x == y ? z : y;
              int x2 = x;
              if(sig == sig::ZMAX) {
                std::swap(x2, y2);
              }
              Term leq = arena.make(sig::ZLEQ, {Term::var(env.name_of(AVar{store_aty, x2})), Term::var(env.name_of(AVar{store_aty, y2}))});
              auto cs = arena.children_mut(tnf[i]);
              cs[0] = *constant_var(1);
              cs[1] = leq;
            }
            break;
          }
          case sig::EQUIV:
          case sig::ZEQ: {
            if(vstore[x] == ONE) {
              replace_by_equivalence(y, z, i, stats.eliminated_equality_constraints());
            }
            /** x = (x = k) -> false (k = 0), x in {0,1} (k = 1: both `0 = (0 = 1)` and `1 = (1 = 1)` hold) or x = 0 */
            else if(x == y && z_is_c) {
              if(vstore[z] == ZERO) {
                vstore.meet_bot();
              }
              else if(vstore[z] == ONE) {
                vstore.embed(x, universe_type(0,1));
              }
              else {
                vstore.embed(x, ZERO);
              }
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            else if(y == z) {
              vstore.embed(x, ONE);
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            break;
          }
          case sig::ZLEQ: {
            /** x = (x <= k) -> x = 0 (k < 0), x = 1 (k > 0), false (k = 0) */
            if(x == y && z_is_c) {
              int k = vstore[z].lb();
              if(k < 0) {
                vstore.embed(x, ZERO);
              }
              else if(k > 0) {
                vstore.embed(x, ONE);
              }
              else { /** no solution with k == 0 */
                vstore.meet_bot();
              }
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            /** x = (k <= x) -> x = 0 (k > 1), x = 1 (k < 1), x in {0,1} (k = 1). */
            else if(x == z && y_is_c) {
              int k = vstore[y].lb();
              if(k > 1) {
                vstore.embed(x, ZERO);
              }
              else if(k < 1) {
                vstore.embed(x, ONE);
              }
              else { /** true whenever k = 1, the truth value `x` is in {0,1} (a real temporary over floating-point numbers is not bounded otherwise). */
                vstore.embed(x, universe_type(0,1));
              }
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            else if(y == z) {
              vstore.embed(x, ONE);
              eliminate(eliminated_formulas, i, stats.eliminated_constraints_by_as());
            }
            break;
          }
          /** No rule for the other operators, in particular the real ones (e.g., `sig::RADD`, `sig::RLEQ`): the constraint is kept as it is. */
          default: break;
        }
      }
    }
    return has_changed || elim_cons != stats.eliminated_constraints_by_as() || elim_eq != stats.eliminated_equality_constraints();
  }

private:
  /** The rules on integer operators are valid in a store of floating-point numbers, except those computing on the values of the store as integers. */
  static constexpr bool over_integers = !std::is_floating_point_v<typename universe_type::value_type>;

  /** The variable of the constant `k` in the store, named as by `ternarize`: `__CONSTANT_<k>` in a store of integers, `__CONSTANT_R_*` in a store of floating-point numbers.
   * `{}` if there is no such variable (it is created by `ternarize` when `k` is used, or when it is given in its `constants`). */
  std::optional<Term> constant_var(int k) const {
    std::string name = over_integers ? int_constant_name(k) : real_constant_name(battery::make_tuple(double(k), double(k)));
    if(env.contains(name.c_str())) {
      return Term::var(SymID(name));
    }
    return {};
  }

  /** Find operation in union-find algorithm.
   * An additional invariant is that:
   *   forall x. store[x] >= store[find(x)]
   * That is, the root node contains the meet of all domains in the equivalence class.
  */
  CUDA int find(int x) {
    int root = x;
    while(equivalence_classes[root] != root) {
      root = equivalence_classes[root];
    }
    while(equivalence_classes[x] != root) {
      int parent = equivalence_classes[x];
      sub->embed(parent, (*sub)[x]);
      equivalence_classes[x] = root;
      x = parent;
    }
    return root;
  }

  /** A simple merge operation in union-find algorithm. */
  CUDA void merge(int x, int y) {
    int rx = find(x);
    int ry = find(y);
    if(rx != ry) {
      // Easier to debug and more robust for testing: use the root with the smallest index.
      if(rx < ry) battery::swap(rx, ry);
      equivalence_classes[rx] = ry;
      sub->embed(ry, (*sub)[rx]);
    }
  }

public:
  CUDA void meet_equivalence_classes() {
    for(int i = 0; i < equivalence_classes.size(); ++i) {
      int root = find(i);
      sub->embed(root, (*sub)[i]);
    }
    for(int i = 0; i < equivalence_classes.size(); ++i) {
      int root = find(i);
      sub->embed(i, (*sub)[root]);
    }
  }

  /** Eliminate the constraints of `tnf` that are already entailed by the sub-domain.
   * `is_entailed(c)` must tell whether the constraint `c` is entailed; deciding that requires
   * interpreting `c` in the sub-domain, which is the job of the interpretation layer, not of the
   * simplifier. */
  /** `is_entailed` is called on the constraints of `tnf`, terms of `arena`. */
  template <class Alloc2, class IsEntailed>
  CUDA void eliminate_entailed_constraints(const FormulaArena<Alloc2>& arena, battery::span<const Term> tnf, SimplifierStats& stats, IsEntailed&& is_entailed) {
    for(int i = 0; i < tnf.size(); ++i) {
      if(!is_tnf(arena, tnf[i]) || eliminated_formulas.test(i)) {
        continue;
      }
      if(is_entailed(tnf[i])) {
        eliminate(eliminated_formulas, i, stats.eliminated_entailed_constraints());
      }
    }
  }

  template <class Alloc2>
  CUDA void eliminate_useless_variables(const FormulaArena<Alloc2>& arena, battery::span<const Term> tnf, SimplifierStats& stats) {
    /** Keep only the variables that are representative and occur in at least one TNF constraint. */
    eliminated_variables.set();
    for(int i = 0; i < tnf.size(); ++i) {
      if(!eliminated_formulas.test(i)) {
        eliminated_variables.set(find(var_of(arena.child(tnf[i], 0)).vid()), false);
        eliminated_variables.set(find(var_of(arena.child(tnf[i], 1, 0)).vid()), false);
        eliminated_variables.set(find(var_of(arena.child(tnf[i], 1, 1)).vid()), false);
      }
    }
    // The bitset can contain more 1s than the number of variables, hence we adjust the value using `vars()`.
    stats.eliminated_useless_variables() = eliminated_variables.count() - (eliminated_variables.size() - vars());
    // To follow the other statistics, we only count the newly eliminated variables.
    for(int i = 0; i < stats.eliminated_useless_variables_.size() - 1; ++i) {
      stats.eliminated_useless_variables() -= stats.eliminated_useless_variables_[i];
    }
    /** Eliminated variables might still occur in the variables we need to print.
     * Therefore, we save them in `constants`. */
    for(int i = 0; i < sub->vars(); ++i) {
      int root = find(i);
      constants[i] = sub->project(root);
    }
  }

private:
  /** The logical constraint describing the domain `u` of the variable `x`.
   * A real variable keeps the exact bounds of `u` (`x ≥. lb ∧ x ≤. ub`, or `x =. [lb..lb]` if `u` is a single value).
   * An integer or Boolean variable has integer bounds, also in a store over floating-point numbers. */
  template <class Alloc2, class U>
  Term domain_of(FormulaArena<Alloc2>& arena, AVar x, const U& u) const {
    if(u.is_bot()) { return Term::boolean(false); }
    if(u.is_top()) { return Term::boolean(true); }
    Term var = Term::var(env.name_of(x));
    if constexpr(!over_integers) {
      if(env[x].sort.is_real()) {
        double lb = u.lb().load();
        double ub = u.ub().load();
        if(u.lb().is_top()) {
          return arena.make(sig::RLEQ, {var, arena.make_real(ub, ub)});
        }
        else if(u.ub().is_top()) {
          return arena.make(sig::RGEQ, {var, arena.make_real(lb, lb)});
        }
        else if(lb == ub) {
          return arena.make(sig::REQ, {var, arena.make_real(lb, ub)});
        }
        return arena.make(sig::AND, {
          arena.make(sig::RGEQ, {var, arena.make_real(lb, lb)}),
          arena.make(sig::RLEQ, {var, arena.make_real(ub, ub)})});
      }
    }
    if(u.lb().is_top()) {
      return arena.make(sig::ZLEQ, {var, arena.make_int(static_cast<logic_int>(u.ub().load()))});
    }
    else if(u.ub().is_top()) {
      return arena.make(sig::ZGEQ, {var, arena.make_int(static_cast<logic_int>(u.lb().load()))});
    }
    Term set = arena.make_set({arena.make_int(static_cast<logic_int>(u.lb().load())), arena.make_int(static_cast<logic_int>(u.ub().load()))});
    return arena.make(sig::IN, {var, set});
  }

  /** The representative of `term` (a variable), or its constant if it is eliminated.
   * If the variable is eliminated, but still appears in a constraint at this stage, it is an "extra" constraint not in TNF: the variable is substituted by its constant. */
  template <class Alloc2>
  Term substitute_var(FormulaArena<Alloc2>& arena, Term term) const {
    AVar x = var_of(term);
    int root = equivalence_classes[x.vid()];
    if(x.vid() != root) {
      x = AVar{store_aty, root};
      term = Term::var(env.name_of(x));
    }
    if(eliminated_variables.test(x.vid())) {
      if constexpr(!over_integers) {
        if(env[x].sort.is_real()) {
          return arena.make_real((*sub)[x.vid()].lb().load(), (*sub)[x.vid()].ub().load());
        }
      }
      logic_int k = static_cast<logic_int>((*sub)[x.vid()].lb().load());
      if(env[x].sort.is_bool()) {
        return Term::boolean(k != 0);
      }
      return arena.make_int(k);
    }
    return term;
  }

public:
  /** Given `term` (any formula, not necessarily in TNF), substitute in place each variable by its representative, or by its constant if it is eliminated.
   * \return `term`, or the substituted variable if `term` is a variable. */
  template <class Alloc2>
  Term substitute(FormulaArena<Alloc2>& arena, Term term) const {
    if(term.is_var()) {
      return substitute_var(arena, term);
    }
    if(arena.is_app(term)) {
      size_t n = arena.arity(term);
      for(size_t i = 0; i < n; ++i) {
        Term c = arena.child(term, i);
        Term substituted = substitute(arena, c);
        if(substituted != c) {
          arena.children_mut(term)[i] = substituted;
        }
      }
    }
    return term;
  }

  /** The stage `deinterpret` on `arena`, in place: the roots become the existentials and the domains of the remaining variables,
   * followed by the non-eliminated constraints of the TNF (the roots at the positions given to `initialize_tnf`), substituted if `substitute`. */
  template <class Alloc2>
  void deinterpret(FormulaArena<Alloc2>& arena, bool substitute) {
    if(is_bot()) {
      arena.clear_roots();
      arena.push_root(Term::boolean(false));
      return;
    }
    if(eliminated_variables.all() || eliminated_formulas.all()) {
      arena.clear_roots();
      return;
    }
    battery::vector<Term, Alloc2> rs(arena.get_allocator());
    for(int i = 0; i < equivalence_classes.size(); ++i) {
      if(equivalence_classes[i] == i && !eliminated_variables.test(i)) {
        const auto& x = env[AVar{store_aty, i}];
        rs.push_back(arena.make_exists(x.name, x.sort));
        rs.push_back(domain_of(arena, AVar{store_aty, i}, constants[i]));
      }
    }
    for(size_t i = 0; i < arena.roots().size(); ++i) {
      if(!eliminated_formulas.test(i)) {
        Term root = arena.roots()[i];
        rs.push_back(substitute ? this->substitute(arena, root) : root);
      }
    }
    arena.set_roots(battery::span<const Term>(rs.data(), rs.size()));
  }
};

} // namespace lala

#endif

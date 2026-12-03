// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_WELLFORMED_HPP
#define LALA_CORE_WELLFORMED_HPP

#include <string>
#include <vector>
#include <optional>
#include <unordered_map>
#include "ast.hpp"
#include "env.hpp"

/** This file checks that a formula is well-formed with respect to the sorted signature (the built-in symbols of `sig`).
 * The sort of each variable is given by an existential quantifier occurring in the formula, or by the environment.
 * There is no implicit coercion between sorts: Booleans, integers and real numbers must be converted explicitly (`sig::BOOL2INT`, `sig::INT2BOOL`, `sig::INT2REAL`, `sig::FLOOR`, `sig::CEIL`, `sig::TRUNC`).
 * Polymorphic symbols (`sig::EQ`, `sig::LEQ`, ..., set symbols and `sig::ITE`) only require their arguments to have the same sort; they are not resolved to monomorphic symbols.
 * Note that the ternary form produced by `ternarize` is not well-formed in general (Booleans are integers in {0,1} there).
 */

namespace lala {

/** Explain why a formula is not well-formed: `subformula` is the smallest subformula exhibiting the problem (a copy, stored as the only root of its arena). */
template <class Allocator>
struct WFDiagnostic {
  FormulaArena<Allocator> subformula;
  std::string message;

  void print() const {
    printf("%% [error] Ill-formed formula.\n");
    printf("%%   Formula: ");
    subformula.print();
    printf("\n%%   Description: %s\n", message.c_str());
  }
};

template <class Allocator>
std::string string_of_sort(const Sort<Allocator>& sort) {
  switch(sort.tag) {
    case Sort<Allocator>::Bool: return "Bool";
    case Sort<Allocator>::Int: return "Int";
    case Sort<Allocator>::Real: return "Real";
    case Sort<Allocator>::Set: return "Set(" + string_of_sort(*sort.sub) + ")";
  }
  return "<unknown sort>";
}

namespace impl {

template <class Alloc, class Env>
class WellformedChecker {
public:
  using allocator_type = Alloc;
  using arena_type = FormulaArena<Alloc>;
  using sort_type = Sort<allocator_type>;
  using diagnostic_type = WFDiagnostic<allocator_type>;

private:
  /** The sort of a term: either a known sort, or the sort `Set(T)` for an unknown `T` (e.g., the empty set). */
  struct SortInfo {
    std::optional<sort_type> sort;
    bool any_set = false;

    SortInfo() = default;
    SortInfo(const sort_type& s): sort(s) {}
    static SortInfo make_any_set() { SortInfo i; i.any_set = true; return i; }
    bool is(typename sort_type::Tag tag) const { return sort.has_value() && sort->tag == tag; }
    bool is_set() const { return any_set || is(sort_type::Set); }
    std::string to_string() const { return sort.has_value() ? string_of_sort(*sort) : "Set(?)"; }
  };

  const arena_type& arena;
  const Env& env;
  /** The sorts of the variables declared in the formula. */
  std::unordered_map<SymID, sort_type> scope;
  diagnostic_type& diag;

  bool error(Term term, const std::string& msg) {
    diag.subformula = FormulaArena<allocator_type>();
    diag.subformula.push_root(diag.subformula.copy_from(arena, term), false);
    diag.message = msg;
    return false;
  }

  std::string name_of(Term term) const {
    return arena.is_builtin(term) ? std::string(string_of_sig_txt(arena.op(term))) : std::string("<extended symbol>");
  }

  static sort_type make_sort(typename sort_type::Tag tag) { return sort_type(tag); }

  /** \return The name of the conversion from `from` to `to`, if any. */
  static std::string conversion_hint(const SortInfo& from, typename sort_type::Tag to) {
    if(from.is(sort_type::Bool) && to == sort_type::Int) { return " (use `bool2int` to convert a Boolean into an integer)"; }
    if(from.is(sort_type::Int) && to == sort_type::Bool) { return " (use `int2bool` to convert an integer into a Boolean)"; }
    if(from.is(sort_type::Int) && to == sort_type::Real) { return " (use `int2real` to convert an integer into a real number)"; }
    if(from.is(sort_type::Bool) && to == sort_type::Real) { return " (use `int2real(bool2int(...))` to convert a Boolean into a real number)"; }
    if(from.is(sort_type::Real) && to == sort_type::Int) { return " (use `floor`, `ceil` or `trunc` to convert a real number into an integer)"; }
    return "";
  }

  static std::string tag_name(typename sort_type::Tag tag) {
    switch(tag) {
      case sort_type::Bool: return "Bool";
      case sort_type::Int: return "Int";
      case sort_type::Real: return "Real";
      default: return "Set";
    }
  }

  /** Two sorts are compatible if they are equal, or if one is `Set(?)` and the other is a set. */
  static bool compatible(const SortInfo& a, const SortInfo& b) {
    if(a.sort.has_value() && b.sort.has_value()) {
      return *a.sort == *b.sort;
    }
    return a.is_set() && b.is_set();
  }

  /** The most precise of two compatible sorts. */
  static SortInfo meet(const SortInfo& a, const SortInfo& b) {
    return a.sort.has_value() ? a : b;
  }

  bool check_arity(Term term, int expected) {
    int n = static_cast<int>(arena.children(term).size());
    if(n != expected) {
      return error(term, "`" + name_of(term) + "` expects " + std::to_string(expected) + " argument(s), but got " + std::to_string(n) + ".");
    }
    return true;
  }

  bool check_min_arity(Term term, int expected) {
    int n = static_cast<int>(arena.children(term).size());
    if(n < expected) {
      return error(term, "`" + name_of(term) + "` expects at least " + std::to_string(expected) + " argument(s), but got " + std::to_string(n) + ".");
    }
    return true;
  }

  bool check_arg(Term term, int i, const SortInfo& actual, typename sort_type::Tag expected) {
    if(actual.is(expected)) {
      return true;
    }
    return error(term, "`" + name_of(term) + "` expects an argument of sort " + tag_name(expected) + ", but argument "
      + std::to_string(i+1) + " has sort " + actual.to_string() + conversion_hint(actual, expected) + ".");
  }

public:
  /** The formula held by the arena (the conjunction of its roots) is a formula.
   * The diagnostics are those of the conjunction `and(roots...)`, although the arena has no such term. */
  bool check_roots() {
    auto roots = arena.roots();
    if(roots.size() == 1) {
      return check_formula(roots[0]);
    }
    std::vector<SortInfo> args;
    args.reserve(roots.size());
    for(size_t i = 0; i < roots.size(); ++i) {
      auto s = infer(roots[i]);
      if(!s.has_value()) {
        return false;
      }
      args.push_back(std::move(*s));
    }
    for(size_t i = 0; i < args.size(); ++i) {
      if(!args[i].is(sort_type::Bool)) {
        diag.subformula = FormulaArena<allocator_type>();
        for(size_t j = 0; j < roots.size(); ++j) {
          diag.subformula.push_root(diag.subformula.copy_from(arena, roots[j]), false);
        }
        diag.message = "`and` expects an argument of sort Bool, but argument " + std::to_string(i + 1) + " has sort "
          + args[i].to_string() + conversion_hint(args[i], sort_type::Bool) + ".";
        return false;
      }
    }
    return true;
  }

private:
  bool check_all_args(Term term, const std::vector<SortInfo>& args, typename sort_type::Tag expected) {
    for(int i = 0; i < args.size(); ++i) {
      if(!check_arg(term, i, args[i], expected)) {
        return false;
      }
    }
    return true;
  }

  bool check_set_arg(Term term, int i, const SortInfo& actual) {
    if(actual.is_set()) {
      return true;
    }
    return error(term, "`" + name_of(term) + "` expects an argument of sort Set, but argument " + std::to_string(i+1) + " has sort " + actual.to_string() + ".");
  }

  /** All the arguments in `[from, args.size())` must have the same sort. */
  std::optional<SortInfo> check_same_sort(Term term, const std::vector<SortInfo>& args, int from = 0) {
    SortInfo res = args[from];
    for(int i = from + 1; i < args.size(); ++i) {
      if(!compatible(res, args[i])) {
        error(term, "`" + name_of(term) + "` expects arguments of the same sort, but argument " + std::to_string(from+1) + " has sort "
          + res.to_string() + " and argument " + std::to_string(i+1) + " has sort " + args[i].to_string() + ".");
        return {};
      }
      res = meet(res, args[i]);
    }
    return res;
  }

  bool declare(Term term) {
    const auto& [lvar, sort] = arena.exists(term);
    std::string name = lvar.to_string();
    sort_type s(sort);
    auto it = scope.find(lvar);
    if(it != scope.end()) {
      if(!(it->second == s)) {
        return error(term, "The variable `" + name + "` is declared with the sorts " + string_of_sort(it->second) + " and " + string_of_sort(s) + ".");
      }
      return true;
    }
    auto var = env.variable_of(lvar);
    if(var.has_value() && !(sort_type(var->get().sort) == s)) {
      return error(term, "The variable `" + name + "` is declared with the sort " + string_of_sort(s) + " but has the sort " + string_of_sort(sort_type(var->get().sort)) + " in the environment.");
    }
    scope.emplace(lvar, s);
    return true;
  }

public:
  WellformedChecker(const arena_type& arena, const Env& env, diagnostic_type& diag): arena(arena), env(env), diag(diag) {}

  /** First pass: collect the existentially quantified variables of `term`. */
  bool collect_existentials(Term term) {
    switch(term.kind()) {
      case TermKind::EXISTS: return declare(term);
      case TermKind::APP: {
        for(int i = 0; i < arena.children(term).size(); ++i) {
          if(!collect_existentials(arena.child(term, i))) {
            return false;
          }
        }
        return true;
      }
      default: return true;
    }
  }

  /** Second pass: infer the sort of `term` and check the sorts of all its subformulas.
   * \return The sort of `term` or `{}` if `term` is not well-formed. */
  std::optional<SortInfo> infer(Term term) {
    switch(term.kind()) {
      case TermKind::BOOL: return SortInfo(make_sort(sort_type::Bool));
      case TermKind::INT: case TermKind::BIG_INT: return SortInfo(make_sort(sort_type::Int));
      case TermKind::REAL: return SortInfo(make_sort(sort_type::Real));
      case TermKind::SET: return infer_set(term);
      case TermKind::VAR: {
        auto it = scope.find(term.var());
        if(it != scope.end()) {
          return SortInfo(it->second);
        }
        auto var = env.variable_of(term.var());
        if(var.has_value()) {
          return SortInfo(sort_type(var->get().sort));
        }
        error(term, "Undeclared variable `" + term.var().to_string() + "`.");
        return {};
      }
      case TermKind::EXISTS: return SortInfo(make_sort(sort_type::Bool));
      case TermKind::APP: {
        // Extended symbols (e.g., search annotations) are opaque.
        if(!arena.is_builtin(term)) {
          return SortInfo(make_sort(sort_type::Bool));
        }
        return infer_app(term);
      }
      default:
        error(term, "Unknown kind of formula.");
        return {};
    }
  }

  /** Check that `term` is a formula, i.e., a well-formed term of sort `Bool`.
   * For instance, the integer term `bool2int(b)` is not a formula, hence it cannot occur at toplevel. */
  bool check_formula(Term term) {
    auto s = infer(term);
    if(!s.has_value()) {
      return false;
    }
    if(!s->is(sort_type::Bool)) {
      return error(term, "A formula must have the sort Bool, but this term has sort " + s->to_string() + conversion_hint(*s, sort_type::Bool) + ".");
    }
    return true;
  }

private:
  std::optional<SortInfo> infer_set(Term term) {
    const auto& set = arena.set_intervals(term);
    if(set.size() == 0) {
      return SortInfo::make_any_set();
    }
    std::optional<SortInfo> elem;
    for(int i = 0; i < set.size(); ++i) {
      for(int b = 0; b < 2; ++b) {
        auto s = infer(b == 0 ? battery::get<0>(set[i]) : battery::get<1>(set[i]));
        if(!s.has_value()) { return {}; }
        if(!elem.has_value()) {
          elem = std::move(s);
        }
        else if(!compatible(*elem, *s)) {
          error(term, "The elements of a set must have the same sort, but we found the sorts " + elem->to_string() + " and " + s->to_string() + ".");
          return {};
        }
        else {
          elem = meet(*elem, *s);
        }
      }
    }
    if(!elem->sort.has_value()) {
      return SortInfo::make_any_set(); // Set of empty sets: we do not track nested unknown sorts.
    }
    return SortInfo(sort_type(sort_type::Set, sort_type(*elem->sort), allocator_type()));
  }

  std::optional<SortInfo> infer_app(Term term) {
    std::vector<SortInfo> args;
    args.reserve(arena.children(term).size());
    for(int i = 0; i < arena.children(term).size(); ++i) {
      auto s = infer(arena.child(term, i));
      if(!s.has_value()) { return {}; }
      args.push_back(std::move(*s));
    }
    const auto Bool = sort_type::Bool;
    const auto Int = sort_type::Int;
    const auto Real = sort_type::Real;
    SymID sig = arena.op(term);
    auto result = [&](typename sort_type::Tag tag) { return std::optional<SortInfo>(SortInfo(make_sort(tag))); };
    switch(sig) {
      case sig::ZNEG: case sig::ZABS:
        if(!check_arity(term, 1) || !check_all_args(term, args, Int)) { return {}; }
        return result(Int);
      case sig::ZSUB: case sig::ZPOW:
      case sig::ZTDIV: case sig::ZTMOD: case sig::ZFDIV: case sig::ZFMOD: case sig::ZCDIV: case sig::ZCMOD: case sig::ZEDIV: case sig::ZEMOD:
        if(!check_arity(term, 2) || !check_all_args(term, args, Int)) { return {}; }
        return result(Int);
      case sig::ZADD: case sig::ZMUL: case sig::ZMIN: case sig::ZMAX:
        if(!check_min_arity(term, 1) || !check_all_args(term, args, Int)) { return {}; }
        return result(Int);
      case sig::RNEG: case sig::RABS: case sig::RSQRT: case sig::REXP: case sig::RLN:
      case sig::RSIN: case sig::RCOS: case sig::RTAN: case sig::RASIN: case sig::RACOS: case sig::RATAN:
      case sig::RSINH: case sig::RCOSH: case sig::RTANH: case sig::RASINH: case sig::RACOSH: case sig::RATANH:
        if(!check_arity(term, 1) || !check_all_args(term, args, Real)) { return {}; }
        return result(Real);
      case sig::RSUB: case sig::RDIV: case sig::RPOW: case sig::RLOG:
        if(!check_arity(term, 2) || !check_all_args(term, args, Real)) { return {}; }
        return result(Real);
      case sig::RNROOT:
        if(!check_arity(term, 2) || !check_arg(term, 0, args[0], Real) || !check_arg(term, 1, args[1], Int)) { return {}; }
        return result(Real);
      case sig::RADD: case sig::RMUL: case sig::RMIN: case sig::RMAX:
        if(!check_min_arity(term, 1) || !check_all_args(term, args, Real)) { return {}; }
        return result(Real);
      case sig::FLOOR: case sig::CEIL: case sig::TRUNC:
        if(!check_arity(term, 1) || !check_all_args(term, args, Real)) { return {}; }
        return result(Int);
      case sig::INT2REAL:
        if(!check_arity(term, 1) || !check_all_args(term, args, Int)) { return {}; }
        return result(Real);
      case sig::BOOL2INT:
        if(!check_arity(term, 1) || !check_all_args(term, args, Bool)) { return {}; }
        return result(Int);
      case sig::INT2BOOL:
        if(!check_arity(term, 1) || !check_all_args(term, args, Int)) { return {}; }
        return result(Bool);
      case sig::ZEQ: case sig::ZNEQ: case sig::ZLEQ: case sig::ZGEQ: case sig::ZLT: case sig::ZGT:
        if(!check_arity(term, 2) || !check_all_args(term, args, Int)) { return {}; }
        return result(Bool);
      case sig::REQ: case sig::RNEQ: case sig::RLEQ: case sig::RGEQ: case sig::RLT: case sig::RGT:
        if(!check_arity(term, 2) || !check_all_args(term, args, Real)) { return {}; }
        return result(Bool);
      case sig::EQ: case sig::NEQ: case sig::LEQ: case sig::GEQ: case sig::LT: case sig::GT:
        if(!check_arity(term, 2) || !check_same_sort(term, args).has_value()) { return {}; }
        return result(Bool);
      case sig::SUBSET: case sig::SUBSETEQ: case sig::SUPSET: case sig::SUPSETEQ:
        if(!check_arity(term, 2) || !check_set_arg(term, 0, args[0]) || !check_set_arg(term, 1, args[1]) || !check_same_sort(term, args).has_value()) { return {}; }
        return result(Bool);
      case sig::UNION: case sig::INTERSECTION: case sig::DIFFERENCE: case sig::SYMMETRIC_DIFFERENCE: {
        if((sig == sig::UNION || sig == sig::INTERSECTION) ? !check_min_arity(term, 1) : !check_arity(term, 2)) { return {}; }
        for(int i = 0; i < args.size(); ++i) {
          if(!check_set_arg(term, i, args[i])) { return {}; }
        }
        return check_same_sort(term, args);
      }
      case sig::COMPLEMENT: case sig::HULL:
        if(!check_arity(term, 1) || !check_set_arg(term, 0, args[0])) { return {}; }
        return args[0];
      case sig::CONVEX:
        if(!check_arity(term, 1) || !check_set_arg(term, 0, args[0])) { return {}; }
        return result(Bool);
      case sig::CARD:
        if(!check_arity(term, 1) || !check_set_arg(term, 0, args[0])) { return {}; }
        return result(Int);
      case sig::IN: {
        if(!check_arity(term, 2) || !check_set_arg(term, 1, args[1])) { return {}; }
        if(args[1].sort.has_value()) {
          SortInfo elem(*args[1].sort->sub);
          if(!compatible(elem, args[0])) {
            error(term, "`in` expects an element of sort " + elem.to_string() + ", but the element has sort " + args[0].to_string() + ".");
            return {};
          }
        }
        return result(Bool);
      }
      case sig::AND: case sig::OR:
        if(!check_all_args(term, args, Bool)) { return {}; }
        return result(Bool);
      case sig::EQUIV: case sig::XOR:
        if(!check_min_arity(term, 2) || !check_all_args(term, args, Bool)) { return {}; }
        return result(Bool);
      case sig::IMPLY:
        if(!check_arity(term, 2) || !check_all_args(term, args, Bool)) { return {}; }
        return result(Bool);
      case sig::NOT:
        if(!check_arity(term, 1) || !check_all_args(term, args, Bool)) { return {}; }
        return result(Bool);
      case sig::ITE:
        if(!check_arity(term, 3) || !check_arg(term, 0, args[0], Bool)) { return {}; }
        return check_same_sort(term, args, 1);
      case sig::MAXIMIZE: case sig::MINIMIZE:
        if(!check_arity(term, 1)) { return {}; }
        if(!args[0].is(Int) && !args[0].is(Real)) {
          error(term, "`" + name_of(term) + "` expects an argument of sort Int or Real, but the argument has sort " + args[0].to_string() + ".");
          return {};
        }
        return result(Bool);
      default:
        error(term, "Unknown symbol `" + name_of(term) + "`.");
        return {};
    }
  }
};

} // namespace impl

/** \return `true` if the term `term` of `arena` is a well-formed formula with respect to the sorted signature, where the sorts of the variables are given by the existential quantifiers in `term` or by `env`.
 * A formula has the sort `Bool`; use `sort_of_term` for terms of other sorts.
 * If `term` is not well-formed, `diag` explains the first error found. */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
bool is_wellformed(const FormulaArena<Alloc>& arena, Term term, const Env& env, WFDiagnostic<Alloc>& diag) {
  impl::WellformedChecker<Alloc, Env> checker(arena, env, diag);
  return checker.collect_existentials(term) && checker.check_formula(term);
}

/** Same as above, when the explanation of the error is not needed. */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
bool is_wellformed(const FormulaArena<Alloc>& arena, Term term, const Env& env = Env()) {
  WFDiagnostic<Alloc> diag;
  return is_wellformed(arena, term, env, diag);
}

/** \return `true` if the formula held by `arena` (the conjunction of its roots) is well-formed. */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
bool is_wellformed(const FormulaArena<Alloc>& arena, const Env& env, WFDiagnostic<Alloc>& diag) {
  impl::WellformedChecker<Alloc, Env> checker(arena, env, diag);
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    if(!checker.collect_existentials(arena.roots()[i])) {
      return false;
    }
  }
  return checker.check_roots();
}

/** Same as above, when the explanation of the error is not needed. */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
  requires (!std::is_same_v<Env, Term>)
bool is_wellformed(const FormulaArena<Alloc>& arena, const Env& env = Env()) {
  WFDiagnostic<Alloc> diag;
  return is_wellformed(arena, env, diag);
}

/** \return The sort of the term `t` of `arena` if it is well-formed, where the sorts of the variables are given by `env` (and the existential quantifiers in `t`).
 * Contrarily to `FormulaArena::sort`, the sort of logical variables is known, and existential quantifiers have the sort `Bool`.
 * The result is `{}` if `t` is not well-formed, or if its sort is a set of unknown elements (e.g., the empty set). */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
std::optional<Sort<Alloc>> sort_of_term(const FormulaArena<Alloc>& arena, Term t, const Env& env = Env()) {
  WFDiagnostic<Alloc> diag;
  impl::WellformedChecker<Alloc, Env> checker(arena, env, diag);
  if(!checker.collect_existentials(t)) { return {}; }
  auto s = checker.infer(t);
  if(s.has_value() && s->sort.has_value()) {
    return std::move(s->sort);
  }
  return {};
}

} // namespace lala

#endif // LALA_CORE_WELLFORMED_HPP

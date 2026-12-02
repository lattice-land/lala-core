// Copyright 2026 Pierre Talbot

#ifndef LALA_CORE_SYMBOL_HPP
#define LALA_CORE_SYMBOL_HPP

#include <cstdio>
#include <string>
#include <vector>
#include <algorithm>
#include <optional>
#include <unordered_map>
#include <functional>
#include "battery/utility.hpp"
#include "battery/string.hpp"

namespace lala {

/** The identifiers `0..NUM_BUILTIN_SYMBOLS-1` are reserved for the built-in function and predicate symbols (the constants of `sig` in `ast.hpp`).
 * They are anonymous: no variable or extended symbol can have the same identifier. */
inline constexpr int NUM_BUILTIN_SYMBOLS = 88;

/** The table of the symbols, shared by the whole process.
 * The identifiers of the symbols are dense: they are given in increasing order, starting from 0.
 * A symbol is either named (`intern`), or anonymous (`fresh`), e.g. a temporary variable introduced by a transformation.
 * An anonymous symbol takes no space in the table, which only stores the named symbols:
 *   - name -> identifier in O(1), by hashing;
 *   - identifier -> name in O(log n), by a binary search in `named`, which is sorted because identifiers only grow.
 * Each name is stored once: the keys of `ids` are the only copies of the names, and `named` points to them.
 * The nodes of a `std::unordered_map` are never moved (not even when the table is rehashed), hence these pointers remain valid.
 * The table is only used on the host (not on the GPU), and it is not thread-safe.
 * The symbols are never removed. */
class SymbolTable {
  std::unordered_map<std::string, int> ids;
  /** The named symbols, sorted by identifier. */
  std::vector<std::pair<int, const std::string*>> named;
  int next_id;

  SymbolTable(): next_id(NUM_BUILTIN_SYMBOLS) {}

  std::vector<std::pair<int, const std::string*>>::const_iterator find_named(int id) const {
    auto it = std::lower_bound(named.begin(), named.end(), id,
      [](const std::pair<int, const std::string*>& p, int id) { return p.first < id; });
    if(it != named.end() && it->first == id) {
      return it;
    }
    return named.end();
  }

public:
  SymbolTable(const SymbolTable&) = delete;
  SymbolTable& operator=(const SymbolTable&) = delete;

  static SymbolTable& instance() {
    static SymbolTable table;
    return table;
  }

  /** \return The identifier of `name`, which is added to the table if it is not already in it. */
  int intern(const std::string& name) {
    auto [it, inserted] = ids.try_emplace(name, next_id);
    if(inserted) {
      named.emplace_back(next_id, &it->first);
      ++next_id;
    }
    return it->second;
  }

  /** \return The identifier of a new anonymous symbol, which has no name and takes no space in the table. */
  int fresh() {
    return next_id++;
  }

  /** \return The identifier of `name` if it is in the table (without adding it). An anonymous symbol is never found. */
  std::optional<int> find(const std::string& name) const {
    auto it = ids.find(name);
    if(it != ids.end()) {
      return it->second;
    }
    return {};
  }

  /** \return `true` if `id` is the identifier of a named symbol. */
  bool is_named(int id) const {
    return find_named(id) != named.end();
  }

  /** \pre `is_named(id)`. */
  const std::string& name(int id) const {
    auto it = find_named(id);
    assert(it != named.end());
    return *it->second;
  }

  /** \return The number of identifiers given so far, named and anonymous. */
  size_t size() const {
    return static_cast<size_t>(next_id);
  }

  /** \return The number of named symbols. */
  size_t num_named() const {
    return named.size();
  }
};

/** A symbol is the name of a logical variable, represented by its identifier in the `SymbolTable`.
 * A symbol can be anonymous (see `fresh`): it has an identifier but no name, which saves memory for the many temporary variables.
 * Comparing and copying symbols is constant time, and they can be used on the GPU.
 * The constructors from strings, `fresh`, `is_named`, `data`, `str` and `to_string` are only available on the host, as they use the `SymbolTable`. */
class SymID {
  int id_;

public:
  /** An invalid symbol. */
  CUDA constexpr SymID(): id_(-1) {}

  /** Intern `name` in the `SymbolTable`. */
  SymID(const char* name): id_(SymbolTable::instance().intern(std::string(name))) {}
  SymID(const std::string& name): id_(SymbolTable::instance().intern(name)) {}
  template <class Alloc>
  SymID(const battery::string<Alloc>& name): SymID(name.data()) {}

  CUDA constexpr SymID(const SymID&) = default;
  CUDA constexpr SymID& operator=(const SymID&) = default;

  /** \return A new anonymous symbol. */
  static SymID fresh() {
    return SymID::from_id(SymbolTable::instance().fresh());
  }

  /** \return The symbol of `name` if `name` is in the `SymbolTable` (without adding it). */
  static std::optional<SymID> find(const char* name) {
    auto id = SymbolTable::instance().find(std::string(name));
    if(id.has_value()) {
      return SymID::from_id(*id);
    }
    return {};
  }

  CUDA static constexpr SymID from_id(int id) {
    SymID s;
    s.id_ = id;
    return s;
  }

  CUDA constexpr int id() const { return id_; }
  CUDA constexpr bool is_valid() const { return id_ >= 0; }

  /** An opaque view of the identifier: it makes `switch(op) { case sig::ZADD: ... }` possible, without converting a symbol to an integer anywhere else. */
  enum class Id : int {};
  CUDA constexpr operator Id() const { return static_cast<Id>(id_); }

  /** \return `true` if the symbol has a name, `false` if it is anonymous (see `fresh`). */
  bool is_named() const {
    return is_valid() && SymbolTable::instance().is_named(id_);
  }

  /** The name of the symbol. \pre `is_named()`. */
  const char* data() const {
    return str().c_str();
  }

  /** The name of the symbol. \pre `is_named()`. */
  const std::string& str() const {
    assert(is_named());
    return SymbolTable::instance().name(id_);
  }

  /** The name of the symbol, or `_<id>` if it is anonymous. */
  std::string to_string() const {
    if(!is_valid()) {
      return "<invalid symbol>";
    }
    if(is_named()) {
      return str();
    }
    return "_" + std::to_string(id_);
  }

  CUDA void print() const {
    #ifdef __CUDA_ARCH__
      printf("#%d", id_);
    #else
      printf("%s", to_string().c_str());
    #endif
  }
};

CUDA constexpr inline bool operator==(const SymID& a, const SymID& b) { return a.id() == b.id(); }
CUDA constexpr inline bool operator!=(const SymID& a, const SymID& b) { return a.id() != b.id(); }
CUDA constexpr inline bool operator<(const SymID& a, const SymID& b) { return a.id() < b.id(); }
CUDA constexpr inline bool operator<=(const SymID& a, const SymID& b) { return a.id() <= b.id(); }
CUDA constexpr inline bool operator>(const SymID& a, const SymID& b) { return a.id() > b.id(); }
CUDA constexpr inline bool operator>=(const SymID& a, const SymID& b) { return a.id() >= b.id(); }

} // namespace lala

/** Hashing a symbol is hashing its identifier, so `SymID` can be the key of a `std::unordered_map`. */
template <>
struct std::hash<lala::SymID> {
  size_t operator()(const lala::SymID& s) const noexcept {
    return std::hash<int>{}(s.id());
  }
};

#endif // LALA_CORE_SYMBOL_HPP

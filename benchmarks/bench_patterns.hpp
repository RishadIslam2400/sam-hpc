#pragma once

#include "sam_hpc/core/CSRMatrix.hpp"
#include "sam_hpc/sam/sparsityPattern.hpp"
#include "sam_hpc/util/config.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace bench {

/// Parses the -u option: "source" builds patterns from the source A_k, "union" from the
/// union of A_k and A_0. Exits on any other value.
inline patternMatrix parse_pattern_matrix(const std::string &name) {
  if (name == "source")
    return patternMatrix::source;
  if (name == "union")
    return patternMatrix::union_max;
  std::cerr << "error: unknown pattern variant '" << name << "'. Valid: source | union" << std::endl;
  std::exit(2);
}

/// Splits `text` at each `separator`, skipping empty items. Items are not trimmed.
inline std::vector<std::string> split_list(const std::string &text, char separator = ',') {
  std::vector<std::string> items;
  std::stringstream stream(text);
  for (std::string item; std::getline(stream, item, separator);)
    if (!item.empty())
      items.push_back(item);
  return items;
}

/// Parses `text` as a number, or exits if any of it is not part of the number.
///
/// @param option  Option name used in the error message, such as "--global".
inline double parse_number(const std::string &text, const char *option) {
  char *parse_end = nullptr;
  const double value = std::strtod(text.c_str(), &parse_end);
  if (text.empty() || *parse_end != '\0') {
    std::cerr << "error: " << option << " value '" << text << "' is not a number" << std::endl;
    std::exit(2);
  }
  return value;
}

/// Formats a parameter for a pattern label, with the default stream format: up to six
/// significant digits and no trailing zeros, such as 0.05 or 1e-07.
inline std::string fmt(double value) {
  std::ostringstream stream;
  stream << value;
  return stream.str();
}

/// Returns the structure of `matrix` as a pattern, with all values set to 1.
template <typename T>
csr::CSRMatrix<int> structure_of(const csr::CSRMatrix<T> &matrix) {
  csr::CSRMatrix<int> structure;
  structure.m_rows = matrix.m_rows;
  structure.m_cols = matrix.m_cols;
  structure.m_nnz = matrix.m_nnz;
  structure.m_row_pointers = matrix.m_row_pointers;
  structure.m_col_indices = matrix.m_col_indices;
  structure.m_vals.assign(matrix.m_nnz, 1);
  return structure;
}

/// The pattern families to run and their parameters, parsed once from the configuration.
struct pattern_set {
  std::string families;          ///< Selected families, as given in cfg.patterns.
  std::vector<double> global;    ///< Thresholds for GlobalThresholdPattern, from --global.
  std::vector<double> column;    ///< tau values for ColumnThresholdPattern, from --column.
  std::vector<size_t> fixed;     ///< Entries per row for FixedNNZPattern, from --fixed.
  /// Named stencils from -o, as {name, offsets}.
  std::vector<std::pair<std::string, std::vector<long>>> stencils;
  int level = 2;                 ///< Extension level, from --level. Checked here only.

  /// Parses the lists in `cfg`, and exits on a malformed value or a level below 1.
  ///
  /// -o holds stencils separated by ';', each written as name=offset,offset,... or just
  /// offset,offset,... in which case it is named "stencil[N]" for N offsets.
  explicit pattern_set(const config_t &cfg) : families(cfg.patterns), level(cfg.level) {
    for (const auto &value_text : split_list(cfg.global_list))
      global.push_back(parse_number(value_text, "--global"));
    for (const auto &value_text : split_list(cfg.column_list))
      column.push_back(parse_number(value_text, "--column"));
    for (const auto &value_text : split_list(cfg.fixed_list))
      fixed.push_back(static_cast<size_t>(parse_number(value_text, "--fixed")));
    for (const auto &item : split_list(cfg.offsets, ';')) {
      const auto equals_pos = item.find('=');
      const bool has_name = equals_pos != std::string::npos;
      const std::vector<long> offsets = parse_offsets(has_name ? item.substr(equals_pos + 1) : item);
      std::string name = has_name ? item.substr(0, equals_pos)
                                  : "stencil[" + std::to_string(offsets.size()) + "]";
      if (name.empty() || offsets.empty()) {
        std::cerr << "error: -o item '" << item << "' is not [name=]offset,offset,..." << std::endl;
        std::exit(2);
      }
      stencils.emplace_back(std::move(name), offsets);
    }
    if (level < 1) {
      std::cerr << "error: --level must be >= 1" << std::endl;
      std::exit(2);
    }
  }

  /// Whether `family` is among the selected families.
  bool selects(const char *family) const { return list_selects(families, family); }
};

/// Calls visit(label, params) once for every selected pattern, where `params` is one of
/// the pattern types of sparsityPattern.hpp.
///
/// Families always run in this order, whatever their order in the configuration:
/// target, simple, global, column, fixed, stencil. Within a family, values run in the
/// order given.
///
/// @param target_structure  Pattern of A_0 for the "target" family, or null to skip it.
///                          Must stay alive while the patterns are built.
template <typename F>
void for_each_pattern(const pattern_set &patterns, const csr::CSRMatrix<int> *target_structure, F &&visit) {
  if (patterns.selects("target") && target_structure)
    visit(std::string("S(A_0)"), ExplicitPattern{target_structure});
  if (patterns.selects("simple"))
    visit(std::string("S(A_k)"), SimplePattern{});
  if (patterns.selects("global"))
    for (double threshold : patterns.global)
      visit("global " + fmt(threshold), GlobalThresholdPattern{threshold});
  if (patterns.selects("column"))
    for (double tau : patterns.column)
      visit("column " + fmt(tau), ColumnThresholdPattern{tau});
  if (patterns.selects("fixed"))
    for (size_t max_row_nnz : patterns.fixed)
      visit("fixed " + std::to_string(max_row_nnz), FixedNNZPattern{max_row_nnz});
  // Mesh stencils are restricted to the source's structure, so offsets that wrap past a mesh
  // boundary onto a non-neighbour are dropped (Carr et al.'s boundary adjustment).
  if (patterns.selects("stencil"))
    for (const auto &[name, offsets] : patterns.stencils)
      visit(name, StencilPattern{offsets, true});
}

} // namespace bench
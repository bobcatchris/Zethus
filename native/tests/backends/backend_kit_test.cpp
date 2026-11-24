// Unit tests for the plugin-side kit: status mapping, bounded error records, the exception barrier,
// the generation-checked handle table, descriptor validation, operand extents and the column-major
// mapping. None of it touches a plugin, a device or a vendor library.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/gemm.hpp"
#include "zethus/backend/handle_table.hpp"
#include "zethus/backend/host_gemm.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/backend/status.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

// ----------------------------------------------------------------------------------- the layout as C++ sees it
// The same numbers abi_c_check.c freezes for C. A compiler pair that disagrees would break the plugin
// boundary silently; here it breaks the build.

static_assert(sizeof(void*) == 8);
static_assert(sizeof(zethus_error) == 320);
static_assert(offsetof(zethus_error, status) == 4);
static_assert(offsetof(zethus_error, vendor_code) == 8);
static_assert(offsetof(zethus_error, vendor_api) == 16);
static_assert(offsetof(zethus_error, message) == 64);
static_assert(sizeof(zethus_buffer_ref) == 16);
static_assert(sizeof(zethus_backend_description) == 280);
static_assert(offsetof(zethus_backend_description, build_libraries) == 120);
static_assert(sizeof(zethus_gemm_type_combo) == 16);
static_assert(sizeof(zethus_gemm_impl_info) == 368);
static_assert(offsetof(zethus_gemm_impl_info, combos) == 112);
static_assert(sizeof(zethus_context_options) == 16);
static_assert(sizeof(zethus_context_info) == 344);
static_assert(offsetof(zethus_context_info, library_versions) == 216);
static_assert(sizeof(zethus_gemm_desc) == 136);
static_assert(offsetof(zethus_gemm_desc, alpha) == 112);
static_assert(offsetof(zethus_gemm_desc, implementation) == 128);
static_assert(sizeof(zethus_gemm_report) == 56);
static_assert(offsetof(zethus_backend_api, gemm_run) == 16 + 12 * 8);  // the last 1.0 entry
// ABI 1.1 appended these; nothing before them moved. ABI 1.2 added the geometry of CONV and DEPTH_TO_SPACE to the end of
// the descriptor, after the 72 bytes of 1.1 (240 in all); ABI 1.4 appended the attention geometry after that (288) and ABI 1.5 the
// Veda tile-order geometry (328).
static_assert(ZETHUS_OP_DESC_SIZE_1_1 == 72);
static_assert(offsetof(zethus_op_desc, extent) == 72);
static_assert(ZETHUS_OP_DESC_SIZE_1_2 == 240);
static_assert(offsetof(zethus_op_desc, attn_batch) == ZETHUS_OP_DESC_SIZE_1_2);
static_assert(ZETHUS_OP_DESC_SIZE_1_4 == 288 && offsetof(zethus_op_desc, attn_head_group) + sizeof(std::int64_t) == ZETHUS_OP_DESC_SIZE_1_4);
static_assert(offsetof(zethus_op_desc, veda_head_first) == ZETHUS_OP_DESC_SIZE_1_4);
static_assert(ZETHUS_OP_DESC_SIZE_1_5 == 328 && sizeof(zethus_op_desc) == ZETHUS_OP_DESC_SIZE_1_5);
static_assert(offsetof(zethus_op_desc, rows) == 24);
static_assert(offsetof(zethus_op_desc, eps) == 56);
static_assert(offsetof(zethus_backend_api, op_check) == 16 + 13 * 8);
static_assert(offsetof(zethus_backend_api, op_run) == 16 + 14 * 8);
// ABI 1.10 appended three entries (the uploads that overlap the compute); nothing before them moved.
static_assert(offsetof(zethus_backend_api, context_mark) == 16 + 15 * 8);
static_assert(offsetof(zethus_backend_api, buffer_upload_async) == 16 + 16 * 8);
static_assert(offsetof(zethus_backend_api, context_fence_uploads) == 16 + 17 * 8);
// ABI 1.16 appended one (the plugin's own device-memory counters); nothing before it moved, and the description kept its 280 bytes.
static_assert(offsetof(zethus_backend_api, context_memory) == 16 + 18 * 8);
// ABI 1.27 appended the four step-graph entries; nothing before them moved.
static_assert(offsetof(zethus_backend_api, graph_begin) == 16 + 19 * 8);
static_assert(offsetof(zethus_backend_api, graph_destroy) == 16 + 22 * 8);
static_assert(sizeof(zethus_backend_api) == 16 + 23 * 8);
static_assert(ZETHUS_CONTEXT_MEMORY_SIZE_1_16 == 40 && sizeof(zethus_context_memory) == ZETHUS_CONTEXT_MEMORY_SIZE_1_16);
static_assert(offsetof(zethus_context_memory, live_bytes) == 8 && offsetof(zethus_context_memory, frees) == 32);
static_assert(ZETHUS_BACKEND_FLAG_DEVICE == 1u && ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS == 2u);

namespace {

zethus_error new_record() {
  zethus_error e;
  zethus_error_init(&e);
  return e;
}

zethus_gemm_desc good_desc() {
  zethus_gemm_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.m = 4;
  d.n = 5;
  d.k = 6;
  d.batch = 1;
  d.a_type = ZETHUS_DTYPE_F32;
  d.b_type = ZETHUS_DTYPE_F32;
  d.c_type = ZETHUS_DTYPE_F32;
  d.compute_type = ZETHUS_DTYPE_F32;
  d.lda = 6;
  d.ldb = 5;
  d.ldc = 5;
  d.alpha = 1.0;
  d.beta = 0.0;
  return d;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ status

ZT_TEST(kit_status, mapping_is_stable_and_round_trips) {
  ZT_CHECK_EQ(to_abi_status(Errc::Ok), ZETHUS_OK);
  ZT_CHECK_EQ(to_abi_status(Errc::InvalidArgument), ZETHUS_ERROR_INVALID_ARGUMENT);
  ZT_CHECK_EQ(to_abi_status(Errc::Unsupported), ZETHUS_ERROR_UNSUPPORTED);
  ZT_CHECK_EQ(to_abi_status(Errc::OutOfMemory), ZETHUS_ERROR_OUT_OF_MEMORY);
  ZT_CHECK_EQ(to_abi_status(Errc::Device), ZETHUS_ERROR_DEVICE);
  ZT_CHECK_EQ(to_abi_status(Errc::Version), ZETHUS_ERROR_VERSION);
  ZT_CHECK_EQ(to_abi_status(Errc::InvalidHandle), ZETHUS_ERROR_INVALID_HANDLE);
  ZT_CHECK_EQ(to_abi_status(Errc::Cancelled), ZETHUS_ERROR_CANCELLED);
  ZT_CHECK_EQ(to_abi_status(Errc::Internal), ZETHUS_ERROR_INTERNAL);
  ZT_CHECK_EQ(to_abi_status(Errc::NotFound), ZETHUS_ERROR_NOT_FOUND);
  // Codes that belong to file formats and the OS have no ABI twin; they fold to the nearest meaning.
  ZT_CHECK_EQ(to_abi_status(Errc::Corrupt), ZETHUS_ERROR_INVALID_ARGUMENT);
  ZT_CHECK_EQ(to_abi_status(Errc::LimitExceeded), ZETHUS_ERROR_INVALID_ARGUMENT);
  ZT_CHECK_EQ(to_abi_status(Errc::Io), ZETHUS_ERROR_INTERNAL);

  for (Errc code : {Errc::Ok, Errc::InvalidArgument, Errc::Unsupported, Errc::OutOfMemory, Errc::Device, Errc::Version,
                    Errc::InvalidHandle, Errc::Cancelled, Errc::Internal, Errc::NotFound}) {
    ZT_CHECK(from_abi_status(to_abi_status(code)) == code);
  }
  ZT_CHECK(from_abi_status(12345) == Errc::Internal);  // a status nobody defined is a plugin defect
  ZT_CHECK_EQ(std::string(abi_status_name(ZETHUS_ERROR_DEVICE)), std::string("ZETHUS_ERROR_DEVICE"));
  ZT_CHECK_EQ(std::string(abi_status_name(12345)), std::string("ZETHUS_ERROR_UNKNOWN"));
}

ZT_TEST(kit_status, copy_text_is_bounded_terminated_and_utf8_safe) {
  char buf[8];

  std::memset(buf, 'x', sizeof buf);
  copy_text(buf, sizeof buf, "hello");
  ZT_CHECK_EQ(std::string(buf), std::string("hello"));

  std::memset(buf, 'x', sizeof buf);
  copy_text(buf, sizeof buf, "0123456789");  // 10 characters into 8 bytes: 7 and the terminator
  ZT_CHECK_EQ(std::string(buf), std::string("0123456"));
  ZT_CHECK_EQ(static_cast<int>(buf[7]), 0);

  std::memset(buf, 'x', sizeof buf);
  copy_text(buf, 1, "abc");  // capacity one: just the terminator
  ZT_CHECK_EQ(static_cast<int>(buf[0]), 0);
  ZT_CHECK_EQ(static_cast<int>(buf[1]), 'x');

  std::memset(buf, 'x', sizeof buf);
  copy_text(buf, 0, "abc");  // capacity zero: nothing is written
  ZT_CHECK_EQ(static_cast<int>(buf[0]), 'x');

  copy_text(nullptr, 8, "abc");  // no destination: no crash

  // "ab" + U+00E9 (two bytes) into four bytes: the lead byte would fit but its continuation byte would
  // not, so the copy stops before the character instead of cutting it in half.
  char four[4];
  std::memset(four, 'x', sizeof four);
  copy_text(four, sizeof four, std::string("ab\xC3\xA9"));
  ZT_CHECK_EQ(std::string(four), std::string("ab"));
  // The same text into five bytes fits whole.
  char five[5];
  copy_text(five, sizeof five, std::string("ab\xC3\xA9"));
  ZT_CHECK_EQ(std::string(five), std::string("ab\xC3\xA9"));
  // A three-byte character (U+20AC) cut after its first or second byte is dropped entirely.
  char six[5];
  copy_text(six, sizeof six, std::string("ab\xE2\x82\xAC"));
  ZT_CHECK_EQ(std::string(six), std::string("ab"));
}

ZT_TEST(kit_status, report_fills_a_usable_record_and_leaves_others_alone) {
  Error e = make_error(Errc::Device, "boom");
  e.vendor_api = "hipMalloc";
  e.vendor_code = 2;

  zethus_error rec = new_record();
  ZT_CHECK_EQ(report(&rec, e), ZETHUS_ERROR_DEVICE);
  ZT_CHECK_EQ(rec.status, ZETHUS_ERROR_DEVICE);
  ZT_CHECK_EQ(rec.vendor_code, 2);
  ZT_CHECK_EQ(std::string(rec.vendor_api), std::string("hipMalloc"));
  ZT_CHECK_EQ(std::string(rec.message), std::string("boom"));

  ZT_CHECK_EQ(report(nullptr, e), ZETHUS_ERROR_DEVICE);  // no record: the status still comes back

  zethus_error small = new_record();
  small.struct_size = 8;
  std::memset(small.message, 'z', sizeof small.message);
  ZT_CHECK_EQ(report(&small, e), ZETHUS_ERROR_DEVICE);
  ZT_CHECK_EQ(static_cast<int>(small.message[0]), 'z');  // too small to be written: untouched
  ZT_CHECK(!error_record_usable(&small));
  ZT_CHECK(!error_record_usable(nullptr));
  ZT_CHECK(error_record_usable(&rec));

  // A message longer than the record is cut, terminated, and never overflows.
  Error long_error = make_error(Errc::Internal, std::string(1000, 'q'));
  zethus_error big = new_record();
  report(&big, long_error);
  ZT_CHECK_EQ(std::strlen(big.message), sizeof(big.message) - 1);
}

ZT_TEST(kit_status, report_fixed_appends_detail_within_the_record) {
  zethus_error rec = new_record();
  ZT_CHECK_EQ(report_fixed(&rec, Errc::Internal, "prefix: ", "detail"), ZETHUS_ERROR_INTERNAL);
  ZT_CHECK_EQ(std::string(rec.message), std::string("prefix: detail"));
  ZT_CHECK_EQ(report_fixed(&rec, Errc::OutOfMemory, "out of memory"), ZETHUS_ERROR_OUT_OF_MEMORY);
  ZT_CHECK_EQ(std::string(rec.message), std::string("out of memory"));
  ZT_CHECK_EQ(std::string(rec.vendor_api), std::string());

  const std::string huge(2000, 'd');
  ZT_CHECK_EQ(report_fixed(&rec, Errc::Internal, "prefix: ", huge.c_str()), ZETHUS_ERROR_INTERNAL);
  ZT_CHECK_EQ(std::strlen(rec.message), sizeof(rec.message) - 1);
  ZT_CHECK_EQ(std::string(rec.message, 8), std::string("prefix: "));
}

ZT_TEST(kit_status, guarded_is_a_barrier) {
  zethus_error rec = new_record();

  // Success leaves the record exactly as it was.
  rec.status = 77;
  ZT_CHECK_EQ(guarded(&rec, []() -> Status { return {}; }), ZETHUS_OK);
  ZT_CHECK_EQ(rec.status, 77);

  // A returned error is mapped and described.
  rec = new_record();
  ZT_CHECK_EQ(guarded(&rec, []() -> Status { return make_error(Errc::NotFound, "gone"); }), ZETHUS_ERROR_NOT_FOUND);
  ZT_CHECK_EQ(std::string(rec.message), std::string("gone"));

  // An exception never escapes: it becomes INTERNAL and carries its own text.
  rec = new_record();
  ZT_CHECK_EQ(guarded(&rec, []() -> Status { throw std::runtime_error("kaboom"); }), ZETHUS_ERROR_INTERNAL);
  ZT_CHECK(std::string(rec.message).find("C++ exception caught at the plugin boundary") != std::string::npos);
  ZT_CHECK(std::string(rec.message).find("kaboom") != std::string::npos);

  rec = new_record();
  ZT_CHECK_EQ(guarded(&rec, []() -> Status { throw std::bad_alloc(); }), ZETHUS_ERROR_OUT_OF_MEMORY);
  ZT_CHECK(rec.message[0] != '\0');

  rec = new_record();
  ZT_CHECK_EQ(guarded(&rec, []() -> Status { throw 42; }), ZETHUS_ERROR_INTERNAL);
  ZT_CHECK(std::string(rec.message).find("unknown C++ exception") != std::string::npos);

  // With no record at all the status still comes back.
  ZT_CHECK_EQ(guarded(nullptr, []() -> Status { throw std::runtime_error("x"); }), ZETHUS_ERROR_INTERNAL);
}

// --------------------------------------------------------------------------------------------- handle table

ZT_TEST(kit_handles, insert_find_erase_and_stale_handles) {
  HandleTable<int> table;
  const auto h1 = table.insert(10);
  const auto h2 = table.insert(20);
  ZT_REQUIRE_OK(h1);
  ZT_REQUIRE_OK(h2);
  ZT_CHECK(h1.value() != 0 && h2.value() != 0 && h1.value() != h2.value());
  ZT_CHECK_EQ(table.size(), 2u);
  ZT_REQUIRE(table.find(h1.value()) != nullptr);
  ZT_CHECK_EQ(*table.find(h1.value()), 10);
  ZT_CHECK_EQ(*table.find(h2.value()), 20);

  const auto taken = table.erase(h1.value());
  ZT_REQUIRE(taken.has_value());
  ZT_CHECK_EQ(*taken, 10);
  ZT_CHECK(table.find(h1.value()) == nullptr);
  ZT_CHECK(!table.erase(h1.value()).has_value());  // erasing twice
  ZT_CHECK_EQ(table.size(), 1u);

  // The slot is reused, the handle is not: the old one stays dead.
  const auto h3 = table.insert(30);
  ZT_REQUIRE_OK(h3);
  ZT_CHECK(h3.value() != h1.value());
  ZT_CHECK(table.find(h1.value()) == nullptr);
  ZT_CHECK_EQ(*table.find(h3.value()), 30);
  ZT_CHECK_EQ(table.size(), 2u);

  // Zero, all ones, an index past the table and a wrong generation are all dead.
  ZT_CHECK(table.find(0) == nullptr);
  ZT_CHECK(table.find(~std::uint64_t{0}) == nullptr);
  ZT_CHECK(table.find(std::uint64_t{0xffffffff}) == nullptr);
  ZT_CHECK(table.find(h3.value() + (std::uint64_t{1} << 32)) == nullptr);
  ZT_CHECK(table.find(h3.value() + 7) == nullptr);
  ZT_CHECK(!table.erase(0).has_value());
}

ZT_TEST(kit_handles, a_tag_keeps_tables_apart) {
  HandleTable<int> a(1), b(2);
  const auto ha = a.insert(5);
  const auto hb = b.insert(6);
  ZT_REQUIRE_OK(ha);
  ZT_REQUIRE_OK(hb);
  ZT_CHECK(ha.value() != hb.value());  // same slot, same generation, different tag
  ZT_CHECK(b.find(ha.value()) == nullptr);
  ZT_CHECK(a.find(hb.value()) == nullptr);
  ZT_CHECK(!b.erase(ha.value()).has_value());
  ZT_CHECK(a.find(ha.value()) != nullptr);  // the foreign erase changed nothing
  ZT_CHECK_EQ(*a.find(ha.value()), 5);
}

ZT_TEST(kit_handles, a_slot_about_to_wrap_is_retired_not_reused) {
  HandleTable<int> table(0, 0xfffe);  // generations 0xfffe, 0xffff, then the counter would wrap
  const auto h1 = table.insert(1);
  ZT_REQUIRE_OK(h1);
  ZT_REQUIRE(table.erase(h1.value()).has_value());  // slot goes back with generation 0xffff
  const auto h2 = table.insert(2);
  ZT_REQUIRE_OK(h2);
  ZT_CHECK(h2.value() != h1.value());
  ZT_CHECK_EQ(table.retired_slots(), 0u);
  ZT_REQUIRE(table.erase(h2.value()).has_value());  // generation 0xffff is spent: the slot is retired
  ZT_CHECK_EQ(table.retired_slots(), 1u);

  const auto h3 = table.insert(3);  // a different slot
  ZT_REQUIRE_OK(h3);
  ZT_CHECK(h3.value() != h1.value() && h3.value() != h2.value());
  ZT_CHECK(table.find(h1.value()) == nullptr);
  ZT_CHECK(table.find(h2.value()) == nullptr);
  ZT_CHECK_EQ(*table.find(h3.value()), 3);
}

ZT_TEST(kit_handles, a_hundred_thousand_reuses_never_revive_a_handle) {
  HandleTable<int> table;
  const auto first = table.insert(0);
  ZT_REQUIRE_OK(first);
  ZT_REQUIRE(table.erase(first.value()).has_value());
  std::set<std::uint64_t> seen{first.value()};
  bool revived = false;
  bool repeated = false;
  for (int i = 0; i < 200000; ++i) {
    const auto h = table.insert(i);
    if (!h.ok()) {
      ZT_REQUIRE_OK(h);
    }
    if (!seen.insert(h.value()).second) repeated = true;  // a handle value handed out twice
    if (table.erase(h.value()).has_value() == false) revived = true;
    if (table.find(h.value()) != nullptr) revived = true;  // a freed handle that is live again
    if (i % 5000 == 0 && table.find(first.value()) != nullptr) revived = true;
  }
  ZT_CHECK(!revived);
  ZT_CHECK(!repeated);
  ZT_CHECK(table.find(first.value()) == nullptr);
  ZT_CHECK(table.empty());
  ZT_CHECK_EQ(table.retired_slots(), 3u);  // 200,000 uses / 65,535 generations per slot
}

ZT_TEST(kit_handles, drain_returns_everything_and_empties_the_table) {
  HandleTable<std::string> table;
  std::vector<std::uint64_t> handles;
  for (int i = 0; i < 5; ++i) {
    const auto h = table.insert("v" + std::to_string(i));
    ZT_REQUIRE_OK(h);
    handles.push_back(h.value());
  }
  ZT_REQUIRE(table.erase(handles[1]).has_value());
  ZT_REQUIRE(table.erase(handles[3]).has_value());
  auto all = table.drain();
  ZT_CHECK_EQ(all.size(), 3u);
  std::set<std::string> values;
  for (const auto& entry : all) values.insert(entry.second);
  ZT_CHECK(values == (std::set<std::string>{"v0", "v2", "v4"}));
  ZT_CHECK(table.empty());
  for (std::uint64_t h : handles) ZT_CHECK(table.find(h) == nullptr);
  for (const auto& entry : all) ZT_CHECK(entry.first == handles[0] || entry.first == handles[2] || entry.first == handles[4]);
}

// ------------------------------------------------------------------------------------- descriptor validation

ZT_TEST(kit_gemm, a_good_descriptor_becomes_a_problem) {
  zethus_gemm_desc d = good_desc();
  d.trans_b = 1;
  d.ldb = 6;  // B stored [n, k]
  d.alpha = 2.5;
  d.beta = -1.0;
  const auto p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_EQ(p.value().m, 4);
  ZT_CHECK_EQ(p.value().n, 5);
  ZT_CHECK_EQ(p.value().k, 6);
  ZT_CHECK_EQ(p.value().batch, 1);
  ZT_CHECK(!p.value().trans_a);
  ZT_CHECK(p.value().trans_b);
  ZT_CHECK(p.value().a_type == DType::F32 && p.value().compute_type == DType::F32);
  ZT_CHECK_EQ(p.value().lda, 6);
  ZT_CHECK_EQ(p.value().ldb, 6);
  ZT_CHECK_EQ(p.value().ldc, 5);
  ZT_CHECK_EQ(p.value().alpha, 2.5);
  ZT_CHECK_EQ(p.value().beta, -1.0);
  ZT_CHECK(p.value().implementation.empty());
}

ZT_TEST(kit_gemm, names_are_copied_up_to_sixty_four_bytes) {
  zethus_gemm_desc d = good_desc();
  const std::string name(200, 'n');
  d.implementation = name.c_str();
  const auto p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_EQ(p.value().implementation.size(), 64u);
  d.implementation = "rocblas_gemm_ex";
  const auto q = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q.value().implementation, std::string("rocblas_gemm_ex"));
}

ZT_TEST(kit_gemm, the_descriptor_rules_one_field_at_a_time) {
  struct Case {
    const char* what;
    void (*mutate)(zethus_gemm_desc&);
  };
  const Case cases[] = {
      {"struct_size", [](zethus_gemm_desc& d) { d.struct_size = 16; }},
      {"flags", [](zethus_gemm_desc& d) { d.flags = 4; }},
      {"m", [](zethus_gemm_desc& d) { d.m = 0; }},
      {"n", [](zethus_gemm_desc& d) { d.n = -1; }},
      {"k", [](zethus_gemm_desc& d) { d.k = 0; }},
      {"batch", [](zethus_gemm_desc& d) { d.batch = 0; }},
      {"trans_a", [](zethus_gemm_desc& d) { d.trans_a = 2; }},
      {"trans_b", [](zethus_gemm_desc& d) { d.trans_b = 2; }},
      {"a_type", [](zethus_gemm_desc& d) { d.a_type = 0; }},
      {"b_type", [](zethus_gemm_desc& d) { d.b_type = 16; }},
      {"c_type", [](zethus_gemm_desc& d) { d.c_type = -3; }},
      {"compute_type", [](zethus_gemm_desc& d) { d.compute_type = 0; }},
      {"lda", [](zethus_gemm_desc& d) { d.lda = 5; }},
      {"ldb", [](zethus_gemm_desc& d) { d.ldb = 4; }},
      {"ldc", [](zethus_gemm_desc& d) { d.ldc = 4; }},
      {"alpha", [](zethus_gemm_desc& d) { d.alpha = std::numeric_limits<double>::quiet_NaN(); }},
      {"beta", [](zethus_gemm_desc& d) { d.beta = std::numeric_limits<double>::infinity(); }},
  };
  for (const Case& c : cases) {
    zethus_gemm_desc d = good_desc();
    c.mutate(d);
    const auto p = validate_gemm_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument) {
      zt::record_failure(__FILE__, __LINE__, std::string("a bad ") + c.what + " was not reported as INVALID_ARGUMENT");
    } else if (p.error().message.find(c.what) == std::string::npos && std::string(c.what) != "struct_size") {
      zt::record_failure(__FILE__, __LINE__, std::string("the message for a bad ") + c.what + " does not name it: " + p.error().message);
    }
  }
  ZT_CHECK_ERR(validate_gemm_desc(nullptr), Errc::InvalidArgument);
}

ZT_TEST(kit_gemm, integer_compute_needs_integral_int32_scalars) {
  zethus_gemm_desc d = good_desc();
  d.a_type = ZETHUS_DTYPE_I8;
  d.b_type = ZETHUS_DTYPE_I8;
  d.c_type = ZETHUS_DTYPE_I32;
  d.compute_type = ZETHUS_DTYPE_I32;
  d.alpha = 2.0;
  d.beta = -3.0;
  ZT_CHECK_OK(validate_gemm_desc(&d));
  d.alpha = 2147483647.0;
  d.beta = -2147483648.0;
  ZT_CHECK_OK(validate_gemm_desc(&d));  // the int32 limits themselves are fine
  d.alpha = 2147483648.0;
  ZT_CHECK_ERR(validate_gemm_desc(&d), Errc::InvalidArgument);
  d.alpha = 1.0;
  d.beta = -2147483649.0;
  ZT_CHECK_ERR(validate_gemm_desc(&d), Errc::InvalidArgument);
  d.beta = 0.25;
  ZT_CHECK_ERR(validate_gemm_desc(&d), Errc::InvalidArgument);
}

ZT_TEST(kit_gemm, batch_strides_must_clear_one_member) {
  zethus_gemm_desc d = good_desc();
  d.batch = 3;
  d.stride_a = 24;  // (4-1)*6+6
  d.stride_b = 30;  // (6-1)*5+5
  d.stride_c = 20;  // (4-1)*5+5
  ZT_CHECK_OK(validate_gemm_desc(&d));
  d.stride_a = 23;
  ZT_CHECK_ERR_MSG(validate_gemm_desc(&d), Errc::InvalidArgument, "stride_a");
  d.stride_a = 24;
  d.stride_b = 29;
  ZT_CHECK_ERR_MSG(validate_gemm_desc(&d), Errc::InvalidArgument, "stride_b");
  d.stride_b = 30;
  d.stride_c = 0;
  ZT_CHECK_ERR_MSG(validate_gemm_desc(&d), Errc::InvalidArgument, "stride_c");
  d.stride_c = -20;
  ZT_CHECK_ERR_MSG(validate_gemm_desc(&d), Errc::InvalidArgument, "stride_c");
  // With batch 1 the strides are not looked at.
  d.batch = 1;
  d.stride_c = 0;
  ZT_CHECK_OK(validate_gemm_desc(&d));
}

ZT_TEST(kit_gemm, extents_include_padding_and_strides) {
  zethus_gemm_desc d = good_desc();
  auto p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  auto e = gemm_extents(p.value());
  ZT_REQUIRE_OK(e);
  ZT_CHECK_EQ(e.value().a.elements, 24u);  // (4-1)*6 + 6
  ZT_CHECK_EQ(e.value().a.bytes, 96u);
  ZT_CHECK_EQ(e.value().b.elements, 30u);  // (6-1)*5 + 5
  ZT_CHECK_EQ(e.value().b.bytes, 120u);
  ZT_CHECK_EQ(e.value().c.elements, 20u);  // (4-1)*5 + 5
  ZT_CHECK_EQ(e.value().c.bytes, 80u);

  d.lda = 9;
  d.ldb = 8;
  d.ldc = 8;
  p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  e = gemm_extents(p.value());
  ZT_REQUIRE_OK(e);
  ZT_CHECK_EQ(e.value().a.elements, 33u);  // (4-1)*9 + 6
  ZT_CHECK_EQ(e.value().b.elements, 45u);  // (6-1)*8 + 5
  ZT_CHECK_EQ(e.value().c.elements, 29u);  // (4-1)*8 + 5

  // Batched: the last member starts (batch-1) strides in and is one member long.
  d = good_desc();
  d.batch = 3;
  d.stride_a = 30;
  d.stride_b = 40;
  d.stride_c = 25;
  d.a_type = ZETHUS_DTYPE_F16;
  p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  e = gemm_extents(p.value());
  ZT_REQUIRE_OK(e);
  ZT_CHECK_EQ(e.value().a.elements, 24u + 2u * 30u);
  ZT_CHECK_EQ(e.value().a.bytes, (24u + 2u * 30u) * 2u);  // F16
  ZT_CHECK_EQ(e.value().b.elements, 30u + 2u * 40u);
  ZT_CHECK_EQ(e.value().c.elements, 20u + 2u * 25u);
}

ZT_TEST(kit_gemm, an_extent_that_overflows_is_an_error_not_a_wrap) {
  zethus_gemm_desc d = good_desc();
  d.m = std::int64_t{1} << 40;
  d.n = 1;
  d.k = 1;
  d.lda = std::int64_t{1} << 40;
  d.ldb = 1;
  d.ldc = 1;
  const auto p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);  // each field is individually fine
  ZT_CHECK_ERR_MSG(gemm_extents(p.value()), Errc::InvalidArgument, "overflows 64 bits");

  // Bytes overflow even when elements do not.
  d = good_desc();
  d.a_type = ZETHUS_DTYPE_F64;
  d.m = 1;
  d.k = std::int64_t{1} << 62;
  d.lda = d.k;
  d.ldb = 5;
  const auto q = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_ERR_MSG(gemm_extents(q.value()), Errc::InvalidArgument, "overflows 64 bits");
}

ZT_TEST(kit_gemm, thirty_two_bit_limits_are_exact) {
  zethus_gemm_desc d = good_desc();
  d.m = 2147483647;  // INT32_MAX
  d.k = 1;
  d.lda = 1;
  d.n = 1;
  d.ldb = 1;
  d.ldc = 1;
  auto p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_OK(check_int32_dimensions(p.value(), "rocblas_gemm_ex"));
  d.m = 2147483648ll;
  p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  const Status st = check_int32_dimensions(p.value(), "rocblas_gemm_ex");
  ZT_CHECK_ERR_MSG(st, Errc::Unsupported, "32-bit");
  ZT_CHECK_ERR_MSG(st, Errc::Unsupported, "rocblas_gemm_ex");
}

// ----------------------------------------------------------------------------------- column-major mapping

ZT_TEST(kit_gemm, the_operand_swap_is_written_once_and_correct) {
  zethus_gemm_desc d = good_desc();  // m=4 n=5 k=6
  d.trans_a = 1;
  d.lda = 4;  // A stored [k, m]
  d.trans_b = 0;
  d.batch = 2;
  d.stride_a = 24;
  d.stride_b = 30;
  d.stride_c = 20;
  d.alpha = 3.0;
  d.beta = 0.5;
  const auto p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  const ColumnMajorGemm cm = to_column_major(p.value());
  // first = B, second = A; the BLAS m is the row count of C^T, which is n.
  ZT_CHECK_EQ(cm.m, 5);
  ZT_CHECK_EQ(cm.n, 4);
  ZT_CHECK_EQ(cm.k, 6);
  ZT_CHECK_EQ(cm.batch, 2);
  ZT_CHECK(!cm.trans_first);   // B is not transposed
  ZT_CHECK(cm.trans_second);   // A is
  ZT_CHECK_EQ(cm.ld_first, 5);   // ldb
  ZT_CHECK_EQ(cm.ld_second, 4);  // lda
  ZT_CHECK_EQ(cm.ldc, 5);
  ZT_CHECK_EQ(cm.stride_first, 30);
  ZT_CHECK_EQ(cm.stride_second, 24);
  ZT_CHECK_EQ(cm.stride_c, 20);
  ZT_CHECK(cm.first_type == DType::F32 && cm.second_type == DType::F32 && cm.c_type == DType::F32);
  ZT_CHECK_EQ(cm.alpha, 3.0);
  ZT_CHECK_EQ(cm.beta, 0.5);

  int a = 0, b = 0, c = 0;
  GemmOperands ops;
  ops.a = &a;
  ops.b = &b;
  ops.c = &c;
  const ColumnMajorOperands cmo = to_column_major(ops);
  ZT_CHECK(cmo.first == &b);
  ZT_CHECK(cmo.second == &a);
  ZT_CHECK(cmo.c == &c);
}

ZT_TEST(kit_gemm, the_swapped_call_computes_the_row_major_product) {
  // C[2x3] = A[2x2] * B[2x3] with plain row-major arrays, through the column-major host reference.
  const float A[4] = {1, 2, 3, 4};
  const float B[6] = {1, 0, 2, 0, 1, 3};
  float C[6] = {};
  zethus_gemm_desc d = good_desc();
  d.m = 2;
  d.n = 3;
  d.k = 2;
  d.lda = 2;
  d.ldb = 3;
  d.ldc = 3;
  const auto p = validate_gemm_desc(&d);
  ZT_REQUIRE_OK(p);
  GemmOperands ops;
  ops.a = A;
  ops.b = B;
  ops.c = C;
  ZT_CHECK_OK(host_gemm_colmajor(to_column_major(p.value()), to_column_major(ops)));
  const float want[6] = {1, 2, 8, 3, 4, 18};
  for (int i = 0; i < 6; ++i) ZT_CHECK_EQ(C[i], want[i]);
}

ZT_TEST(kit_gemm, host_reference_lists_what_it_runs) {
  ZT_CHECK(!host_gemm_combos().empty());
  for (const GemmCombo& combo : host_gemm_combos()) ZT_CHECK(host_gemm_supports(combo));
  ZT_CHECK(!host_gemm_supports({DType::F8E4M3, DType::F8E4M3, DType::F16, DType::F32}));
  ZT_CHECK(host_gemm_supports({DType::F32, DType::F32, DType::F32, DType::F32}));
  ZT_CHECK(host_gemm_supports({DType::I8, DType::I8, DType::I32, DType::I32}));
}

ZT_TEST(kit_gemm, scalars_are_encoded_for_the_compute_type) {
  {
    const auto s = encode_scalar(1.5, DType::F32);
    ZT_REQUIRE_OK(s);
    ZT_CHECK_EQ(s.value().size, 4u);
    float x = 0;
    std::memcpy(&x, s.value().data(), sizeof x);
    ZT_CHECK_EQ(x, 1.5f);
  }
  {
    const auto s = encode_scalar(-2.25, DType::F64);
    ZT_REQUIRE_OK(s);
    ZT_CHECK_EQ(s.value().size, 8u);
    double x = 0;
    std::memcpy(&x, s.value().data(), sizeof x);
    ZT_CHECK_EQ(x, -2.25);
  }
  {
    const auto s = encode_scalar(0.5, DType::F16);
    ZT_REQUIRE_OK(s);
    ZT_CHECK_EQ(s.value().size, 2u);
    std::uint16_t bits = 0;
    std::memcpy(&bits, s.value().data(), sizeof bits);
    ZT_CHECK_EQ(bits, 0x3800u);  // half precision 0.5
  }
  {
    const auto s = encode_scalar(-7.0, DType::I32);
    ZT_REQUIRE_OK(s);
    ZT_CHECK_EQ(s.value().size, 4u);
    std::int32_t x = 0;
    std::memcpy(&x, s.value().data(), sizeof x);
    ZT_CHECK_EQ(x, -7);
  }
  ZT_CHECK_ERR(encode_scalar(1.0, DType::BF16), Errc::Unsupported);
  ZT_CHECK_ERR(encode_scalar(1.0, DType::I8), Errc::Unsupported);
}

// ------------------------------------------------------------------------- the host GEMM's fast path

namespace {

struct Lcg {
  std::uint64_t state;
  explicit Lcg(std::uint64_t seed) : state(seed * 6364136223846793005ull + 1442695040888963407ull) {}
  std::uint32_t next() {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<std::uint32_t>(state >> 33);
  }
  // Values of many magnitudes, so the sums are not exact and any change of order would show.
  float wide() {
    const float unit = static_cast<float>(next() & 0xffffffu) / 8388608.0f - 1.0f;
    const int exponent = static_cast<int>(next() % 9u) - 4;
    float scale = 1.0f;
    for (int i = 0; i < exponent; ++i) scale *= 2.0f;
    for (int i = 0; i > exponent; --i) scale *= 0.5f;
    return unit * scale;
  }
};

std::vector<std::byte> encode_values(DType type, const std::vector<float>& values) {
  std::vector<std::byte> out(values.size() * dtype_size(type));
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::byte* dst = out.data() + i * dtype_size(type);
    if (type == DType::F32) {
      std::memcpy(dst, &values[i], sizeof(float));
    } else {
      const std::uint16_t bits = type == DType::BF16 ? f32_to_bf16(values[i]) : f32_to_f16(values[i]);
      std::memcpy(dst, &bits, sizeof bits);
    }
  }
  return out;
}

struct FastCase {
  std::int64_t m, n, k, batch;
  bool trans_first, trans_second;
  std::int64_t pad;
  double alpha, beta;
};

// Runs the call through the definition and through the fast path on identical inputs and requires identical
// bytes in C, padding included.
void expect_fast_equals_definition(const FastCase& c, const GemmCombo& combo, std::uint64_t seed, bool special_values) {
  ColumnMajorGemm g;
  g.trans_first = c.trans_first;
  g.trans_second = c.trans_second;
  g.m = c.m;
  g.n = c.n;
  g.k = c.k;
  g.batch = c.batch;
  g.first_type = combo.a;
  g.second_type = combo.b;
  g.c_type = combo.c;
  g.compute_type = combo.compute;
  g.ld_first = (c.trans_first ? c.k : c.m) + c.pad;
  g.ld_second = (c.trans_second ? c.n : c.k) + c.pad;
  g.ldc = c.m + c.pad;
  const std::int64_t first_one = c.trans_first ? g.ld_first * (c.m - 1) + c.k : g.ld_first * (c.k - 1) + c.m;
  const std::int64_t second_one = c.trans_second ? g.ld_second * (c.k - 1) + c.n : g.ld_second * (c.n - 1) + c.k;
  const std::int64_t c_one = g.ldc * (c.n - 1) + c.m;
  g.stride_first = c.batch > 1 ? first_one + c.pad : 0;
  g.stride_second = c.batch > 1 ? second_one + c.pad : 0;
  g.stride_c = c.batch > 1 ? c_one + c.pad : 0;
  g.alpha = c.alpha;
  g.beta = c.beta;

  Lcg rng(seed);
  auto draw = [&](std::int64_t one, std::int64_t stride) {
    std::vector<float> v(static_cast<std::size_t>((c.batch - 1) * stride + one));
    for (float& x : v) x = rng.wide();
    if (special_values && v.size() > 8) {
      v[1] = std::numeric_limits<float>::infinity();
      v[v.size() / 2] = std::numeric_limits<float>::quiet_NaN();
      v[v.size() - 2] = -0.0f;
      v[3] = -std::numeric_limits<float>::infinity();
    }
    return v;
  };
  const std::vector<std::byte> first = encode_values(combo.a, draw(first_one, g.stride_first));
  const std::vector<std::byte> second = encode_values(combo.b, draw(second_one, g.stride_second));
  std::vector<float> c_values(static_cast<std::size_t>((c.batch - 1) * g.stride_c + c_one));
  for (float& x : c_values) x = c.beta == 0.0 ? std::numeric_limits<float>::quiet_NaN() : rng.wide();
  const std::vector<std::byte> c_start = encode_values(combo.c, c_values);

  std::vector<std::byte> by_definition = c_start, by_fast_path = c_start;
  ColumnMajorOperands ops;
  ops.first = first.data();
  ops.second = second.data();
  ops.c = by_definition.data();
  ZT_REQUIRE_OK(host_gemm_colmajor_naive(g, ops));
  ops.c = by_fast_path.data();
  ZT_REQUIRE_OK(host_gemm_colmajor(g, ops));
  const bool same = by_definition.size() == by_fast_path.size() &&
                    std::memcmp(by_definition.data(), by_fast_path.data(), by_definition.size()) == 0;
  if (!same) {
    ::zt::record_failure(__FILE__, __LINE__,
                         strf("fast path differs from the definition: %s x %s -> %s, m=%lld n=%lld k=%lld batch=%lld ta=%d tb=%d "
                              "pad=%lld alpha=%g beta=%g",
                              dtype_name(combo.a), dtype_name(combo.b), dtype_name(combo.c), static_cast<long long>(c.m),
                              static_cast<long long>(c.n), static_cast<long long>(c.k), static_cast<long long>(c.batch),
                              c.trans_first ? 1 : 0, c.trans_second ? 1 : 0, static_cast<long long>(c.pad), c.alpha, c.beta));
  }
}

}  // namespace

ZT_TEST(kit_host_gemm, the_fast_path_is_the_definition_bit_for_bit) {
  const GemmCombo combos[] = {
      {DType::F32, DType::F32, DType::F32, DType::F32},    {DType::F16, DType::F16, DType::F16, DType::F32},
      {DType::F16, DType::F16, DType::F32, DType::F32},    {DType::BF16, DType::BF16, DType::BF16, DType::F32},
      {DType::BF16, DType::BF16, DType::F32, DType::F32},
  };
  struct Dims {
    std::int64_t m, n, k;
  };
  // Shapes around the panel (8 rows) and tile (2 columns) edges, a long k, and one large enough to be
  // spread over threads.
  const Dims dims[] = {{1, 1, 1}, {7, 3, 5}, {8, 2, 16}, {9, 5, 33}, {17, 1, 40}, {3, 11, 2}, {16, 16, 64}, {64, 33, 257}};
  std::uint64_t seed = 1;
  for (const GemmCombo& combo : combos) {
    for (const Dims& d : dims) {
      for (const bool ta : {false, true}) {
        for (const bool tb : {false, true}) {
          for (const std::int64_t batch : {std::int64_t{1}, std::int64_t{3}}) {
            expect_fast_equals_definition({d.m, d.n, d.k, batch, ta, tb, static_cast<std::int64_t>(seed % 3), 1.0, 0.0}, combo, ++seed,
                                          false);
          }
        }
      }
    }
    expect_fast_equals_definition({13, 6, 21, 2, true, false, 3, 0.5, 0.0}, combo, ++seed, false);
    expect_fast_equals_definition({13, 6, 21, 2, false, true, 2, 2.0, 0.25}, combo, ++seed, false);
    expect_fast_equals_definition({10, 7, 31, 1, true, true, 0, -1.5, -0.5}, combo, ++seed, false);
    // Infinities, NaN and negative zero run through the same additions in the same order.
    expect_fast_equals_definition({20, 9, 50, 1, false, false, 1, 1.0, 0.0}, combo, ++seed, true);
  }
  // Big enough for the threaded route (more than 2^21 products and several panels).
  const GemmCombo f32{DType::F32, DType::F32, DType::F32, DType::F32};
  const GemmCombo bf16{DType::BF16, DType::BF16, DType::BF16, DType::F32};
  expect_fast_equals_definition({96, 40, 1024, 1, true, true, 0, 1.0, 0.0}, f32, ++seed, false);
  expect_fast_equals_definition({100, 37, 1100, 1, false, false, 2, 1.0, 0.0}, bf16, ++seed, false);
  expect_fast_equals_definition({72, 64, 512, 2, true, true, 1, 0.75, 1.0}, f32, ++seed, false);
}

// ------------------------------------------------------------------------------------------ operations

namespace {

zethus_op_desc op_desc(zethus_op_kind kind, std::uint32_t flags, DType dtype, DType aux, std::int64_t rows, std::int64_t cols,
                       std::int64_t heads = 0, std::int64_t head_dim = 0) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = kind;
  d.flags = flags;
  d.dtype = static_cast<zethus_dtype>(dtype);
  d.aux_dtype = static_cast<zethus_dtype>(aux);
  d.rows = rows;
  d.cols = cols;
  d.heads = heads;
  d.head_dim = head_dim;
  return d;
}

}  // namespace

ZT_TEST(kit_ops, buffer_lists_follow_the_abi_in_call_order) {
  {
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SHIFT, DType::BF16,
                               DType::F32, 3, 5);
    d.eps = 1e-6;
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 4u);
    ZT_CHECK_EQ(std::string(b.value()[0].name), std::string("x"));
    ZT_CHECK_EQ(std::string(b.value()[1].name), std::string("y"));
    ZT_CHECK_EQ(std::string(b.value()[2].name), std::string("weight"));
    ZT_CHECK_EQ(std::string(b.value()[3].name), std::string("shift"));
    ZT_CHECK_EQ(b.value()[0].elements, 15u);
    ZT_CHECK_EQ(b.value()[0].bytes, 30u);
    ZT_CHECK_EQ(b.value()[2].elements, 5u);
    ZT_CHECK_EQ(b.value()[2].bytes, 20u);
    ZT_CHECK(b.value()[1].written && !b.value()[0].written && !b.value()[2].written);
    ZT_CHECK_EQ(b.value()[1].in_place_with, 0);
    ZT_CHECK(p.value().eps == static_cast<float>(1e-6));
  }
  {
    // GATED_RESIDUAL lists y last, and the gate is a vector of the aux type.
    const zethus_op_desc d = op_desc(ZETHUS_OP_GATED_RESIDUAL, 0, DType::F32, DType::BF16, 4, 8);
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 4u);
    ZT_CHECK_EQ(std::string(b.value()[2].name), std::string("gate"));
    ZT_CHECK(b.value()[2].type == DType::BF16 && b.value()[2].elements == 8u);
    ZT_CHECK_EQ(std::string(b.value()[3].name), std::string("y"));
    ZT_CHECK(b.value()[3].written);
    ZT_CHECK_EQ(b.value()[3].in_place_with, 0);
  }
  {
    // HEADS_SPLIT with rotation: x [T, H*D], y [H, T, D], cos and sin [H, T, D/2]. y is never x.
    const zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_SPLIT, ZETHUS_HEADS_SPLIT_ROPE, DType::BF16, DType::F32, 7, 0, 3, 8);
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 4u);
    ZT_CHECK_EQ(b.value()[0].elements, 7u * 3u * 8u);
    ZT_CHECK_EQ(b.value()[1].elements, 7u * 3u * 8u);
    ZT_CHECK_EQ(b.value()[2].elements, 3u * 7u * 4u);
    ZT_CHECK_EQ(b.value()[3].elements, 3u * 7u * 4u);
    ZT_CHECK_EQ(b.value()[1].in_place_with, -1);
  }
  {
    // HEADS_MERGE with a gate: gate is [T, H].
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_MERGE, ZETHUS_HEADS_MERGE_GATE, DType::F32, DType::F32, 7, 0, 3, 8);
    d.scalar = 2.0;
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 3u);
    ZT_CHECK_EQ(b.value()[2].elements, 21u);
    ZT_CHECK(p.value().scalar == 2.0f);
    ZT_CHECK_EQ(b.value()[1].in_place_with, -1);
  }
  {
    // The bias, GELU and softmax lists.
    const zethus_op_desc bias = op_desc(ZETHUS_OP_BIAS_ADD, 0, DType::F32, DType::F32, 2, 6);
    const auto pb = validate_op_desc(&bias);
    ZT_REQUIRE_OK(pb);
    ZT_CHECK_EQ(op_buffers(pb.value()).value().size(), 3u);
    for (const zethus_op_kind kind : {ZETHUS_OP_GELU_TANH, ZETHUS_OP_SOFTMAX_ROWS}) {
      const zethus_op_desc d = op_desc(kind, 0, DType::BF16, DType::Invalid, 2, 6);
      const auto p = validate_op_desc(&d);
      ZT_REQUIRE_OK(p);
      const auto b = op_buffers(p.value());
      ZT_REQUIRE_OK(b);
      ZT_CHECK_EQ(b.value().size(), 2u);
      ZT_CHECK_EQ(b.value()[1].in_place_with, 0);
    }
  }
  {
    // SOFTMAX_ROWS with OUTPUT_AUX: y has the aux type. It can only be x when the two types are the same.
    const zethus_op_desc narrowing = op_desc(ZETHUS_OP_SOFTMAX_ROWS, ZETHUS_SOFTMAX_OUTPUT_AUX, DType::F32, DType::BF16, 3, 10);
    const auto pn = validate_op_desc(&narrowing);
    ZT_REQUIRE_OK(pn);
    const auto bn = op_buffers(pn.value());
    ZT_REQUIRE_OK(bn);
    ZT_REQUIRE_EQ(bn.value().size(), 2u);
    ZT_CHECK(bn.value()[0].type == DType::F32 && bn.value()[0].bytes == 3u * 10u * 4u);
    ZT_CHECK_EQ(std::string(bn.value()[1].name), std::string("y"));
    ZT_CHECK(bn.value()[1].type == DType::BF16 && bn.value()[1].bytes == 3u * 10u * 2u);
    ZT_CHECK(bn.value()[1].written);
    ZT_CHECK_EQ(bn.value()[1].in_place_with, -1);
    ZT_CHECK(describe_op(pn.value()).find("OUTPUT_AUX") != std::string::npos);
    const zethus_op_desc same = op_desc(ZETHUS_OP_SOFTMAX_ROWS, ZETHUS_SOFTMAX_OUTPUT_AUX, DType::F32, DType::F32, 3, 10);
    const auto ps = validate_op_desc(&same);
    ZT_REQUIRE_OK(ps);
    ZT_CHECK_EQ(op_buffers(ps.value()).value()[1].in_place_with, 0);
    // The flag needs its type, and the type needs its flag.
    const zethus_op_desc no_type = op_desc(ZETHUS_OP_SOFTMAX_ROWS, ZETHUS_SOFTMAX_OUTPUT_AUX, DType::F32, DType::Invalid, 3, 10);
    ZT_CHECK_ERR_MSG(validate_op_desc(&no_type), Errc::InvalidArgument, "aux_dtype");
    const zethus_op_desc no_flag = op_desc(ZETHUS_OP_SOFTMAX_ROWS, 0, DType::F32, DType::BF16, 3, 10);
    ZT_CHECK_ERR_MSG(validate_op_desc(&no_flag), Errc::InvalidArgument, "aux_dtype");
  }
}

ZT_TEST(kit_ops, aux_dtype_is_used_exactly_where_a_vector_is) {
  ZT_CHECK(!op_uses_aux(OpKind::RowNorm, ZETHUS_ROWNORM_RMS));
  ZT_CHECK(op_uses_aux(OpKind::RowNorm, ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT));
  ZT_CHECK(op_uses_aux(OpKind::RowNorm, ZETHUS_ROWNORM_SCALE));
  ZT_CHECK(op_uses_aux(OpKind::RowNorm, ZETHUS_ROWNORM_SHIFT));
  ZT_CHECK(op_uses_aux(OpKind::BiasAdd, 0));
  ZT_CHECK(!op_uses_aux(OpKind::GeluTanh, 0));
  ZT_CHECK(!op_uses_aux(OpKind::SoftmaxRows, 0));
  ZT_CHECK(op_uses_aux(OpKind::SoftmaxRows, ZETHUS_SOFTMAX_OUTPUT_AUX));  // aux_dtype is the type of y
  ZT_CHECK(!op_uses_aux(OpKind::HeadsSplit, 0));
  ZT_CHECK(op_uses_aux(OpKind::HeadsSplit, ZETHUS_HEADS_SPLIT_ROPE));
  ZT_CHECK(!op_uses_aux(OpKind::HeadsMerge, 0));
  ZT_CHECK(op_uses_aux(OpKind::HeadsMerge, ZETHUS_HEADS_MERGE_GATE));
  ZT_CHECK(op_uses_aux(OpKind::GatedResidual, 0));

  // And a valid descriptor that needs no vector leaves the problem's aux_dtype Invalid.
  const zethus_op_desc d = op_desc(ZETHUS_OP_GELU_TANH, 0, DType::F32, DType::Invalid, 1, 1);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().aux_dtype == DType::Invalid);
}

ZT_TEST(kit_ops, an_extent_that_overflows_is_an_error_not_a_wrap) {
  const zethus_op_desc d = op_desc(ZETHUS_OP_GELU_TANH, 0, DType::F32, DType::Invalid, std::int64_t{1} << 62, std::int64_t{1} << 20);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);  // the descriptor is well formed...
  ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflows");  // ...it just cannot be sized
  // A tensor that fits in 64 bits but not in 32-bit indexing is listed with its true element count.
  const zethus_op_desc big = op_desc(ZETHUS_OP_GELU_TANH, 0, DType::F32, DType::Invalid, 1 << 16, 1 << 16);
  const auto pb = validate_op_desc(&big);
  ZT_REQUIRE_OK(pb);
  const auto bb = op_buffers(pb.value());
  ZT_REQUIRE_OK(bb);
  ZT_CHECK_EQ(op_max_elements(bb.value()), std::uint64_t{1} << 32);
  ZT_CHECK(op_max_elements(bb.value()) > kOpInt32Elements);
}

ZT_TEST(kit_ops, describe_names_the_operation_and_its_shape) {
  zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE | ZETHUS_ROWNORM_SHIFT,
                             DType::BF16, DType::F32, 64, 4096);
  d.eps = 1e-6;
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("ROW_NORM") != std::string::npos);
  ZT_CHECK(text.find("BF16") != std::string::npos);
  ZT_CHECK(text.find("rows=64") != std::string::npos);
  ZT_CHECK(text.find("cols=4096") != std::string::npos);
  ZT_CHECK(text.find("SCALE_PLUS_ONE") != std::string::npos);
  const zethus_op_desc h = op_desc(ZETHUS_OP_HEADS_SPLIT, 0, DType::F32, DType::Invalid, 9, 0, 4, 16);
  const auto ph = validate_op_desc(&h);
  ZT_REQUIRE_OK(ph);
  const std::string heads = describe_op(ph.value());
  ZT_CHECK(heads.find("tokens=9") != std::string::npos && heads.find("heads=4") != std::string::npos && heads.find("head_dim=16") != std::string::npos);
}

// ABI 1.2: ADD, DEPTH_TO_SPACE and CONV, and the geometry that the last two carry.
ZT_TEST(kit_ops, add_lists_x_a_y_and_y_may_be_x) {
  const zethus_op_desc d = op_desc(ZETHUS_OP_ADD, 0, DType::BF16, DType::Invalid, 3, 7);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 3u);
  ZT_CHECK_EQ(std::string(b.value()[0].name), std::string("x"));
  ZT_CHECK_EQ(std::string(b.value()[1].name), std::string("a"));
  ZT_CHECK_EQ(std::string(b.value()[2].name), std::string("y"));
  ZT_CHECK_EQ(b.value()[1].elements, 21u);
  ZT_CHECK(b.value()[2].written && !b.value()[1].written);
  ZT_CHECK_EQ(b.value()[2].in_place_with, 0);
  ZT_CHECK(!op_uses_aux(OpKind::Add, 0) && !op_uses_aux(OpKind::DepthToSpace, 0) && op_uses_aux(OpKind::Conv, 0));
  ZT_CHECK(op_uses_geometry(OpKind::Conv) && op_uses_geometry(OpKind::DepthToSpace) && !op_uses_geometry(OpKind::Add));
}

ZT_TEST(kit_ops, conv_works_out_its_output_and_lists_its_buffers) {
  zethus_op_desc d = op_desc(ZETHUS_OP_CONV, ZETHUS_CONV_BIAS | ZETHUS_CONV_REPLICATE_AXIS0, DType::BF16, DType::F32, 0, 0);
  d.channels_in = 4;
  d.channels_out = 6;
  d.groups = 2;
  const std::int64_t extent[3] = {5, 8, 9}, stride[3] = {1, 2, 2};
  for (int a = 0; a < 3; ++a) {
    d.extent[a] = extent[a];
    d.stride[a] = stride[a];
    d.kernel[a] = 3;
    d.dilation[a] = 1;
    d.pad_before[a] = 1;
    d.pad_after[a] = 1;
  }
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  // (pad_before + extent + pad_after - dilation * (kernel - 1) - 1) / stride + 1 on each axis.
  ZT_CHECK_EQ(p.value().geometry.out_extent[0], 5);
  ZT_CHECK_EQ(p.value().geometry.out_extent[1], 4);
  ZT_CHECK_EQ(p.value().geometry.out_extent[2], 5);
  ZT_CHECK_EQ(p.value().geometry.groups, 2);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 4u);
  ZT_CHECK_EQ(std::string(b.value()[0].name), std::string("x"));
  ZT_CHECK(b.value()[0].type == DType::BF16 && b.value()[0].elements == 5u * 8u * 9u * 4u);
  ZT_CHECK_EQ(std::string(b.value()[1].name), std::string("y"));
  ZT_CHECK(b.value()[1].type == DType::BF16 && b.value()[1].elements == 5u * 4u * 5u * 6u);
  ZT_CHECK_EQ(b.value()[1].in_place_with, -1);
  ZT_CHECK_EQ(std::string(b.value()[2].name), std::string("weight"));
  ZT_CHECK(b.value()[2].type == DType::F32 && b.value()[2].elements == 6u * 27u * 2u);  // [cout, kT, kH, kW, cin / groups]
  ZT_CHECK_EQ(std::string(b.value()[3].name), std::string("bias"));
  ZT_CHECK(b.value()[3].type == DType::F32 && b.value()[3].elements == 6u);
  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("CONV") != std::string::npos && text.find("BIAS") != std::string::npos && text.find("REPLICATE") != std::string::npos);
  ZT_CHECK(text.find("groups=2") != std::string::npos);

  // Without the bias the list has three entries, and a valid convolution can shrink to one position.
  d.flags = 0;
  d.groups = 1;
  for (int a = 0; a < 3; ++a) {
    d.stride[a] = 1;
    d.pad_before[a] = 0;
    d.pad_after[a] = 0;
    d.extent[a] = 3;
  }
  const auto q = validate_op_desc(&d);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q.value().geometry.out_extent[0] * q.value().geometry.out_extent[1] * q.value().geometry.out_extent[2], 1);
  ZT_CHECK_EQ(op_buffers(q.value()).value().size(), 3u);

  // A dilated kernel that does not fit, and negative padding, are refused with the axis named.
  zethus_op_desc wide = d;
  wide.dilation[1] = 2;  // spans 5 on an extent of 3
  ZT_CHECK_ERR_MSG(validate_op_desc(&wide), Errc::InvalidArgument, "axis 1");
  zethus_op_desc negative = d;
  negative.pad_after[2] = -1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&negative), Errc::InvalidArgument, "pad_after[2]");
}

ZT_TEST(kit_ops, depth_to_space_works_out_its_output_and_lists_its_buffers) {
  zethus_op_desc d = op_desc(ZETHUS_OP_DEPTH_TO_SPACE, ZETHUS_DEPTH_TO_SPACE_DROP_FIRST, DType::F32, DType::Invalid, 0, 0);
  d.channels_out = 5;
  d.channels_in = 5 * 2 * 2 * 2;
  const std::int64_t extent[3] = {2, 3, 4};
  for (int a = 0; a < 3; ++a) {
    d.extent[a] = extent[a];
    d.stride[a] = 2;
  }
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  // The time axis loses its first frame: 2 * 2 - 1.
  ZT_CHECK_EQ(p.value().geometry.out_extent[0], 3);
  ZT_CHECK_EQ(p.value().geometry.out_extent[1], 6);
  ZT_CHECK_EQ(p.value().geometry.out_extent[2], 8);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 2u);
  ZT_CHECK_EQ(b.value()[0].elements, 2u * 3u * 4u * 40u);
  ZT_CHECK_EQ(b.value()[1].elements, 3u * 6u * 8u * 5u);
  ZT_CHECK_EQ(b.value()[1].in_place_with, -1);  // y is never x: the two are different sizes and the elements move
  ZT_CHECK(describe_op(p.value()).find("DROP_FIRST") != std::string::npos);

  // Without DROP_FIRST the time axis keeps every frame.
  d.flags = ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST;
  const auto q = validate_op_desc(&d);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q.value().geometry.out_extent[0], 4);
  ZT_CHECK(describe_op(q.value()).find("WIDTH_FIRST") != std::string::npos);
}

ZT_TEST(kit_ops, the_geometry_fields_belong_to_conv_and_depth_to_space_only) {
  // A descriptor of an older operation carries zeros there, and a 1.1 sized one is read without them.
  zethus_op_desc d = op_desc(ZETHUS_OP_GELU_TANH, 0, DType::F32, DType::Invalid, 2, 3);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_EQ(p.value().geometry.channels_in, 0);
  d.extent[0] = 1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::InvalidArgument, "geometry");
  d.extent[0] = 0;
  d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&d));
  // CONV cannot be described by a descriptor that ends where the 1.1 layout does.
  zethus_op_desc conv = op_desc(ZETHUS_OP_CONV, 0, DType::F32, DType::F32, 0, 0);
  conv.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&conv), Errc::InvalidArgument, "1.2");
}

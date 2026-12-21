#pragma once

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/json.hpp"

namespace zethus::ipc {

// A copy record in a job's result, written from the plugin's own counters (host::CopyStats; zethus/abi/copy_stats.h says what each field
// is). `write_copy_stats` writes the fields by name under a key the caller opens; `write_op_profile` writes `op_profile`: whether the
// host's op profile was on for the record. The profile synchronizes after every call and so drains every copy: under it uploads
// overlapped nothing, and overlap is not scored from such a record. Nothing is written for a backend that does not count - a row of
// zeros is never how a record says that - so a caller asks the context first and calls these only when it answered.
void write_copy_stats(json::Writer& w, const host::CopyStats& copy);
void write_op_profile(json::Writer& w);

}  // namespace zethus::ipc

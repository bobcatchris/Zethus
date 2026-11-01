// Where a job asks whether it was cancelled, named, for the diagnostic that measures how long it goes without asking.
//
// A cancel waits for the rest of the stretch of work it lands in, then for what that work left queued on the device, then for the job's
// teardown. The stretches are the distance between two asks, so a job that names the place of every ask can say between which two places
// the longest ones lie (the pipeline's poll gauge, poll_gauge.hpp, ZETHUS_POLL_GAUGE, does). The name costs one store of a pointer per ask.
//
// The names are shared by every family's code (the H3 runner and the LTX one both ask through here); the H3 namespace has always named
// them unqualified, so it takes them by using-declaration.
#pragma once

#include <functional>

namespace zethus::host {

// The place that is about to ask: a string literal, set by the code that asks just before it does; read by the gauge from inside the ask.
inline thread_local const char* current_poll_site = "";

// Asks `cancel` (null, or an empty function, is no cancel) as `site`.
inline bool ask_cancel(const std::function<bool()>* cancel, const char* site) {
  current_poll_site = site;
  return cancel != nullptr && *cancel && (*cancel)();
}

inline bool ask_cancel(const std::function<bool()>& cancel, const char* site) { return ask_cancel(&cancel, site); }

}  // namespace zethus::host

namespace zethus::h3 {
using host::ask_cancel;
using host::current_poll_site;
}  // namespace zethus::h3

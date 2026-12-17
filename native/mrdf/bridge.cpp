// One host-side MWS instance. The caller owns the session and serializes its calls.
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "PeMrdfVendorDll.h"
#include "MwGpuCallAuth.h"

#define API extern "C" __declspec(dllexport)
namespace {
struct Session {
    // The SDK retains the reserve and experiment strings until the master is freed.
    std::array<unsigned char, Pe::MWS_AUTH_BUFFER_SIZE> buffer{};
    Pe::MwGpuReserveData reserve{buffer.data()};
    std::string method;
    std::vector<MwsValueReference> inputs, outputs;
    PeMrdfVendorDll dll;
    MwsMasterType master = nullptr;
    const MwsSize index = 0;
    bool closed = false;
    bool initial = true;

    ~Session() { close(); }

    bool close() noexcept {
        if (closed) return true;
        closed = true;
        const bool freed = !master || dll.freeInstance(master);
        master = nullptr;
        return dll.unload() && freed;
    }
};
} // namespace

API unsigned mrdf_abi() noexcept { return 100 + sizeof(MwsReal); }

API Session* mrdf_open(const char* path, const char* method, MwsReal dt, MwsReal tolerance,
                       const unsigned* inputs, unsigned ni, const unsigned* outputs, unsigned no,
                       char* error, unsigned capacity) noexcept {
    const auto fail = [&](const char* reason) -> Session* {
        if (capacity) std::snprintf(error, capacity, "%s", reason);
        return nullptr;
    };
    try {
        if (!no || !std::isfinite(dt) || dt <= 0 || !std::isfinite(tolerance) || tolerance <= 0)
            return fail("invalid MWS dimensions or experiment options");
        auto s = std::make_unique<Session>();
        s->method = method;
        if (ni) s->inputs.assign(inputs, inputs + ni);
        s->outputs.assign(outputs, outputs + no);
        std::string detail;
        if (!s->dll.load(path, detail)) return fail(detail.c_str());
        if (!Pe::prepareMwGpuAuthBuffer(s->buffer)) return fail("MWS reserve initialization failed");
        s->master = s->dll.instantiate("PhyMeo", "", nullptr, 1, &s->reserve);
        if (!s->master) return fail("MwsInstantiate failed");
        MwsSimOption options{};
        options.solverMethod = s->method.c_str();
        options.toleranceDefined = mwsTrue;
        options.tolerance = tolerance;
        options.stepSizeDefined = mwsTrue;
        options.stepSize = options.intervalLength = dt;
        options.stopTime = std::numeric_limits<float>::max();
        if (!s->dll.setupExperiment(s->master, options)) return fail("MwsSetupExperiment failed");
        if (!s->dll.setupRealObsVarInfo(s->master, s->outputs.data(), no))
            return fail("MwsSetupRealObsVarInfo failed");
        return s.release();
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown MWS initialization failure");
    }
}

API const char* mrdf_step(Session* s, const MwsReal* u, unsigned ni, MwsReal* y, unsigned no) noexcept {
    if (!s || !s->master || ni != s->inputs.size() || no != s->outputs.size())
        return "invalid MWS session or buffer lengths";
    if (s->initial) {
        if (ni && !s->dll.setReal(s->master, 1, &s->index, s->inputs.data(), ni, u))
            return "MwsSetReal failed during initialization";
        if (s->dll.reset(s->master, 1, &s->index) != MwResetStatus::Returned)
            return "MwsReset failed";
        s->initial = false;
    }
    if (ni && !s->dll.setReal(s->master, 1, &s->index, s->inputs.data(), ni, u))
        return "MwsSetReal failed";
    MwsSize n = 0;
    const MwsSize* indices = nullptr;
    if (s->dll.doStep(s->master, &n, &indices) != MwStepStatus::Succeeded)
        return "MwsDoStep failed";
    if (n) return "MwsDoStep requested reset";
    if (!s->dll.getRealObsVar(s->master, y)) return "MwsGetRealObsVar failed";
    for (unsigned i = 0; i < no; ++i)
        if (!std::isfinite(y[i])) return "non-finite MWS output";
    return nullptr;
}

API int mrdf_close(Session* session) noexcept {
    std::unique_ptr<Session> owner(session);
    return !owner || owner->close();
}

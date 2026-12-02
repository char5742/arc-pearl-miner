#include "arc_igcl.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "igcl_api.h"

namespace {

double item_val(const ctl_oc_telemetry_item_t &it) {
    if (!it.bSupported) return -1.0;
    switch (it.type) {
        case CTL_DATA_TYPE_INT8:   return (double)it.value.data8;
        case CTL_DATA_TYPE_UINT8:  return (double)it.value.datau8;
        case CTL_DATA_TYPE_INT16:  return (double)it.value.data16;
        case CTL_DATA_TYPE_UINT16: return (double)it.value.datau16;
        case CTL_DATA_TYPE_INT32:  return (double)it.value.data32;
        case CTL_DATA_TYPE_UINT32: return (double)it.value.datau32;
        case CTL_DATA_TYPE_INT64:  return (double)it.value.data64;
        case CTL_DATA_TYPE_UINT64: return (double)it.value.datau64;
        case CTL_DATA_TYPE_FLOAT:  return (double)it.value.datafloat;
        case CTL_DATA_TYPE_DOUBLE: return it.value.datadouble;
        default: return -1.0;
    }
}

using FnInit      = ctl_result_t (CTL_APICALL *)(ctl_init_args_t *, ctl_api_handle_t *);
using FnClose     = ctl_result_t (CTL_APICALL *)(ctl_api_handle_t);
using FnEnum      = ctl_result_t (CTL_APICALL *)(ctl_api_handle_t, uint32_t *, ctl_device_adapter_handle_t *);
using FnProps     = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, ctl_device_adapter_properties_t *);
using FnTelem     = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, ctl_power_telemetry_t *);
using FnOcProps   = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, ctl_oc_properties_t *);
using FnReset     = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t);
using FnPwrGetV2  = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double *);
using FnPwrSetV2  = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double);
using FnPwrGet    = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double *);
using FnFreqGetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double *);
using FnFreqSetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double);

struct IgclState {
    std::mutex api_mx;
    std::mutex snap_mx;
    HMODULE dll = nullptr;
    ctl_api_handle_t api = nullptr;
    ctl_device_adapter_handle_t dev = nullptr;
    std::string dev_name;
    uint32_t pci_dev_id = 0;

    FnInit pInit = nullptr;
    FnClose pClose = nullptr;
    FnEnum pEnum = nullptr;
    FnProps pProps = nullptr;
    FnTelem pTelem = nullptr;
    FnOcProps pOcProps = nullptr;
    FnReset pReset = nullptr;
    FnPwrGetV2 pPwrGetV2 = nullptr;
    FnPwrSetV2 pPwrSetV2 = nullptr;
    FnPwrGet pPwrGet = nullptr;
    FnFreqGetV2 pFreqGetV2 = nullptr;
    FnFreqSetV2 pFreqSetV2 = nullptr;

    bool have_prev = false;
    double prev_ts = 0.0;
    double prev_energy = 0.0;

    ArcIgclTelemetry snap;
    std::atomic<bool> running{false};
    std::thread th;
};

IgclState g_igcl;

bool init_igcl_locked(const char *match_name) {
    if (g_igcl.dev) return true;
    g_igcl.dll = LoadLibraryA("ControlLib.dll");
    if (!g_igcl.dll) return false;

    g_igcl.pInit      = (FnInit)GetProcAddress(g_igcl.dll, "ctlInit");
    g_igcl.pClose     = (FnClose)GetProcAddress(g_igcl.dll, "ctlClose");
    g_igcl.pEnum      = (FnEnum)GetProcAddress(g_igcl.dll, "ctlEnumerateDevices");
    g_igcl.pProps     = (FnProps)GetProcAddress(g_igcl.dll, "ctlGetDeviceProperties");
    g_igcl.pTelem     = (FnTelem)GetProcAddress(g_igcl.dll, "ctlPowerTelemetryGet");
    g_igcl.pOcProps   = (FnOcProps)GetProcAddress(g_igcl.dll, "ctlOverclockGetProperties");
    g_igcl.pReset     = (FnReset)GetProcAddress(g_igcl.dll, "ctlOverclockResetToDefault");
    g_igcl.pPwrGetV2  = (FnPwrGetV2)GetProcAddress(g_igcl.dll, "ctlOverclockPowerLimitGetV2");
    g_igcl.pPwrSetV2  = (FnPwrSetV2)GetProcAddress(g_igcl.dll, "ctlOverclockPowerLimitSetV2");
    g_igcl.pPwrGet    = (FnPwrGet)GetProcAddress(g_igcl.dll, "ctlOverclockPowerLimitGet");
    g_igcl.pFreqGetV2 = (FnFreqGetV2)GetProcAddress(g_igcl.dll, "ctlOverclockGpuFrequencyOffsetGetV2");
    g_igcl.pFreqSetV2 = (FnFreqSetV2)GetProcAddress(g_igcl.dll, "ctlOverclockGpuFrequencyOffsetSetV2");

    if (!g_igcl.pInit || !g_igcl.pEnum || !g_igcl.pProps || !g_igcl.pTelem) {
        return false;
    }

    ctl_init_args_t initArgs = {};
    initArgs.Size = sizeof(initArgs);
    initArgs.Version = 0;
    initArgs.AppVersion = CTL_IMPL_VERSION;
    if (g_igcl.pInit(&initArgs, &g_igcl.api) != CTL_RESULT_SUCCESS || !g_igcl.api) {
        return false;
    }

    uint32_t count = 0;
    g_igcl.pEnum(g_igcl.api, &count, nullptr);
    if (count == 0) return false;
    std::vector<ctl_device_adapter_handle_t> devs(count);
    g_igcl.pEnum(g_igcl.api, &count, devs.data());

    int best_idx = -1;
    int best_score = -1;
    std::string best_name;
    uint32_t best_pci = 0;
    std::string want = match_name ? match_name : "";

    for (uint32_t i = 0; i < count; ++i) {
        ctl_device_adapter_properties_t pr = {};
        pr.Size = sizeof(pr);
        pr.Version = 2;
        if (g_igcl.pProps(devs[i], &pr) != CTL_RESULT_SUCCESS) continue;
        std::string nm = pr.name;
        int score = 0;
        if (!want.empty() && nm.find(want) != std::string::npos) score += 100;
        if (nm.find("Arc") != std::string::npos) score += 50;
        if (!(pr.graphics_adapter_properties & CTL_ADAPTER_PROPERTIES_FLAG_INTEGRATED)) score += 20;
        if (score > best_score) {
            best_score = score;
            best_idx = (int)i;
            best_name = nm;
            best_pci = pr.pci_device_id;
        }
    }
    if (best_idx < 0) return false;
    g_igcl.dev = devs[best_idx];
    g_igcl.dev_name = best_name;
    g_igcl.pci_dev_id = best_pci;
    return true;
}

void sample_once() {
    ctl_power_telemetry_t t = {};
    t.Size = sizeof(t);
    t.Version = 1;
    double cur_pwr_pct = -1.0, cur_pwr_mw = -1.0, cur_freq = 0.0;
    ctl_result_t rc = CTL_RESULT_ERROR_UNKNOWN;
    {
        std::lock_guard<std::mutex> lk(g_igcl.api_mx);
        if (!g_igcl.dev || !g_igcl.pTelem) return;
        rc = g_igcl.pTelem(g_igcl.dev, &t);
        if (g_igcl.pPwrGetV2) g_igcl.pPwrGetV2(g_igcl.dev, &cur_pwr_pct);
        if (g_igcl.pPwrGet) g_igcl.pPwrGet(g_igcl.dev, &cur_pwr_mw);
        if (g_igcl.pFreqGetV2) g_igcl.pFreqGetV2(g_igcl.dev, &cur_freq);
    }
    if (rc != CTL_RESULT_SUCCESS) return;

    double ts = item_val(t.timeStamp);
    double energy = item_val(t.gpuEnergyCounter);
    double gpu_w = -1.0;
    if (t.gpuEnergyCounter.bSupported && ts > 0.0) {
        if (g_igcl.have_prev && ts > g_igcl.prev_ts && energy >= g_igcl.prev_energy) {
            gpu_w = (energy - g_igcl.prev_energy) / (ts - g_igcl.prev_ts);
        }
        g_igcl.prev_ts = ts;
        g_igcl.prev_energy = energy;
        g_igcl.have_prev = true;
    }

    std::lock_guard<std::mutex> lk(g_igcl.snap_mx);
    g_igcl.snap.valid = true;
    g_igcl.snap.device_name = g_igcl.dev_name;
    g_igcl.snap.pci_device_id = g_igcl.pci_dev_id;
    if (gpu_w >= 0.0) g_igcl.snap.gpu_power_w = gpu_w;
    g_igcl.snap.gpu_temp_c = item_val(t.gpuCurrentTemperature);
    g_igcl.snap.vram_temp_c = item_val(t.vramCurrentTemperature);
    g_igcl.snap.gpu_clock_mhz = item_val(t.gpuCurrentClockFrequency);
    g_igcl.snap.vram_clock_mhz = item_val(t.vramCurrentClockFrequency);
    g_igcl.snap.gpu_voltage_v = item_val(t.gpuVoltage);
    g_igcl.snap.fan0_rpm = item_val(t.fanSpeed[0]);
    g_igcl.snap.power_limited = t.gpuPowerLimited != 0;
    g_igcl.snap.temp_limited = t.gpuTemperatureLimited != 0;
    g_igcl.snap.current_limited = t.gpuCurrentLimited != 0;
    g_igcl.snap.voltage_limited = t.gpuVoltageLimited != 0;
    g_igcl.snap.power_limit_pct = cur_pwr_pct;
    g_igcl.snap.power_limit_mw = cur_pwr_mw;
    g_igcl.snap.freq_offset_mhz = cur_freq;
}

void sampler_loop() {
    sample_once();
    while (g_igcl.running.load(std::memory_order_relaxed)) {
        for (int i = 0; i < 20 && g_igcl.running.load(std::memory_order_relaxed); ++i) {
            Sleep(100);
        }
        if (g_igcl.running.load(std::memory_order_relaxed)) {
            sample_once();
        }
    }
}

} // namespace

extern "C" int arc_igcl_start(const char *match_name) {
    {
        std::lock_guard<std::mutex> lk(g_igcl.api_mx);
        if (!init_igcl_locked(match_name)) return -1;
    }
    if (!g_igcl.running.exchange(true)) {
        g_igcl.th = std::thread(sampler_loop);
    }
    return 0;
}

extern "C" void arc_igcl_stop(void) {
    if (g_igcl.running.exchange(false)) {
        if (g_igcl.th.joinable()) g_igcl.th.join();
    }
    std::lock_guard<std::mutex> lk(g_igcl.api_mx);
    if (g_igcl.api && g_igcl.pClose) {
        g_igcl.pClose(g_igcl.api);
    }
    g_igcl.api = nullptr;
    g_igcl.dev = nullptr;
    if (g_igcl.dll) {
        FreeLibrary(g_igcl.dll);
        g_igcl.dll = nullptr;
    }
}

extern "C" int arc_igcl_apply_tuning(int set_power_pct, double power_pct,
                                     int set_freq_mhz, double freq_mhz,
                                     char *err_buf, int err_cap) {
    std::lock_guard<std::mutex> lk(g_igcl.api_mx);
    if (!init_igcl_locked(nullptr)) {
        if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "IGCL unavailable");
        return -1;
    }
    if (set_power_pct) {
        if (!g_igcl.pPwrSetV2) {
            if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "power limit V2 unsupported");
            return -1;
        }
        ctl_result_t rc = g_igcl.pPwrSetV2(g_igcl.dev, power_pct);
        if (rc != CTL_RESULT_SUCCESS) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, (size_t)err_cap, "PowerLimitSetV2(%.1f%%) failed rc=0x%x (run as Administrator)",
                         power_pct, (unsigned)rc);
            return -1;
        }
    }
    if (set_freq_mhz) {
        if (!g_igcl.pFreqSetV2) {
            if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "freq offset V2 unsupported");
            return -1;
        }
        ctl_result_t rc = g_igcl.pFreqSetV2(g_igcl.dev, freq_mhz);
        if (rc != CTL_RESULT_SUCCESS) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, (size_t)err_cap, "FreqOffsetSetV2(%.1f MHz) failed rc=0x%x (run as Administrator)",
                         freq_mhz, (unsigned)rc);
            return -1;
        }
    }
    return 0;
}

extern "C" int arc_igcl_reset_tuning(char *err_buf, int err_cap) {
    std::lock_guard<std::mutex> lk(g_igcl.api_mx);
    if (!init_igcl_locked(nullptr) || !g_igcl.pReset) {
        if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "IGCL reset unavailable");
        return -1;
    }
    ctl_result_t rc = g_igcl.pReset(g_igcl.dev);
    if (rc != CTL_RESULT_SUCCESS) {
        if (err_buf && err_cap > 0)
            snprintf(err_buf, (size_t)err_cap, "ResetToDefault failed rc=0x%x (run as Administrator)", (unsigned)rc);
        return -1;
    }
    return 0;
}

extern "C" int arc_igcl_get_snapshot(double *gpu_power_w, double *gpu_temp_c, double *vram_temp_c,
                                     double *gpu_clock_mhz, double *gpu_voltage_v, double *fan0_rpm,
                                     int *power_limited, double *power_limit_pct, double *freq_offset_mhz,
                                     char *dev_name_out, int dev_name_cap) {
    std::lock_guard<std::mutex> lk(g_igcl.snap_mx);
    if (!g_igcl.snap.valid) return 0;
    if (gpu_power_w) *gpu_power_w = g_igcl.snap.gpu_power_w;
    if (gpu_temp_c) *gpu_temp_c = g_igcl.snap.gpu_temp_c;
    if (vram_temp_c) *vram_temp_c = g_igcl.snap.vram_temp_c;
    if (gpu_clock_mhz) *gpu_clock_mhz = g_igcl.snap.gpu_clock_mhz;
    if (gpu_voltage_v) *gpu_voltage_v = g_igcl.snap.gpu_voltage_v;
    if (fan0_rpm) *fan0_rpm = g_igcl.snap.fan0_rpm;
    if (power_limited) *power_limited = g_igcl.snap.power_limited ? 1 : 0;
    if (power_limit_pct) *power_limit_pct = g_igcl.snap.power_limit_pct;
    if (freq_offset_mhz) *freq_offset_mhz = g_igcl.snap.freq_offset_mhz;
    if (dev_name_out && dev_name_cap > 0) {
        snprintf(dev_name_out, (size_t)dev_name_cap, "%s", g_igcl.snap.device_name.c_str());
    }
    return 1;
}

#else
extern "C" int arc_igcl_start(const char *) { return -1; }
extern "C" void arc_igcl_stop(void) {}
extern "C" int arc_igcl_apply_tuning(int, double, int, double, char *err_buf, int err_cap) {
    if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "IGCL is Windows-only");
    return -1;
}
extern "C" int arc_igcl_reset_tuning(char *err_buf, int err_cap) {
    if (err_buf && err_cap > 0) snprintf(err_buf, (size_t)err_cap, "IGCL is Windows-only");
    return -1;
}
extern "C" int arc_igcl_get_snapshot(double *, double *, double *, double *, double *, double *,
                                     int *, double *, double *, char *, int) {
    return 0;
}
#endif

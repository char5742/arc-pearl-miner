#pragma once

#include <cstdint>
#include <string>

struct ArcIgclTelemetry {
    bool valid = false;
    std::string device_name;
    uint32_t pci_device_id = 0;
    double gpu_power_w = -1.0;
    double gpu_temp_c = -1.0;
    double vram_temp_c = -1.0;
    double gpu_clock_mhz = -1.0;
    double vram_clock_mhz = -1.0;
    double gpu_voltage_v = -1.0;
    double fan0_rpm = -1.0;
    bool power_limited = false;
    bool temp_limited = false;
    bool current_limited = false;
    bool voltage_limited = false;
    double power_limit_pct = -1.0;
    double power_limit_min = -1.0;
    double power_limit_max = -1.0;
    double power_limit_mw = -1.0;
    double freq_offset_mhz = 0.0;
    double freq_offset_min = 0.0;
    double freq_offset_max = 0.0;
};

#ifdef __cplusplus
extern "C" {
#endif

/* Start background IGCL sampler (Windows ControlLib.dll; no-op if unavailable).
 * match_name: optional OpenCL device name substring (e.g. "B570", "A770", "Arc"). */
int arc_igcl_start(const char *match_name);
void arc_igcl_stop(void);

/* Apply optional power limit (%) and/or GPU frequency offset (MHz) via IGCL.
 * Requires Administrator privileges on Windows. Returns 0 on success. */
int arc_igcl_apply_tuning(int set_power_pct, double power_pct,
                          int set_freq_mhz, double freq_mhz,
                          char *err_buf, int err_cap);

/* Reset IGCL OC settings to driver default. Returns 0 on success. */
int arc_igcl_reset_tuning(char *err_buf, int err_cap);

/* Copy latest telemetry snapshot. Returns 1 if valid telemetry is available. */
int arc_igcl_get_snapshot(double *gpu_power_w, double *gpu_temp_c, double *vram_temp_c,
                          double *gpu_clock_mhz, double *gpu_voltage_v, double *fan0_rpm,
                          int *power_limited, double *power_limit_pct, double *freq_offset_mhz,
                          char *dev_name_out, int dev_name_cap);

#ifdef __cplusplus
}
#endif

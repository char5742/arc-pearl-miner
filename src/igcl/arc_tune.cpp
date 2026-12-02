#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include "igcl_api.h"

static double item_val(const ctl_oc_telemetry_item_t& it) {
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

static const char* unit_str(ctl_units_t u) {
    switch (u) {
        case CTL_UNITS_FREQUENCY_MHZ: return "MHz";
        case CTL_UNITS_VOLTAGE_VOLTS: return "V";
        case CTL_UNITS_POWER_WATTS: return "W";
        case CTL_UNITS_TEMPERATURE_CELSIUS: return "C";
        case CTL_UNITS_ENERGY_JOULES: return "J";
        case CTL_UNITS_TIME_SECONDS: return "s";
        case CTL_UNITS_ANGULAR_SPEED_RPM: return "RPM";
        case CTL_UNITS_POWER_MILLIWATTS: return "mW";
        case CTL_UNITS_PERCENT: return "%";
        case CTL_UNITS_VOLTAGE_MILLIVOLTS: return "mV";
        default: return "?";
    }
}

using FnInit = ctl_result_t (CTL_APICALL *)(ctl_init_args_t*, ctl_api_handle_t*);
using FnClose = ctl_result_t (CTL_APICALL *)(ctl_api_handle_t);
using FnEnum = ctl_result_t (CTL_APICALL *)(ctl_api_handle_t, uint32_t*, ctl_device_adapter_handle_t*);
using FnProps = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, ctl_device_adapter_properties_t*);
using FnTelem = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, ctl_power_telemetry_t*);
using FnOcProps = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, ctl_oc_properties_t*);
using FnWaiver = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t);
using FnReset = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t);
using FnPwrGetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double*);
using FnPwrSetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double);
using FnPwrGet = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double*);
using FnPwrSet = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double);
using FnFreqGetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double*);
using FnFreqSetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double);
using FnVoltGetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double*);
using FnVoltSetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double);
using FnTempGetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double*);
using FnTempSetV2 = ctl_result_t (CTL_APICALL *)(ctl_device_adapter_handle_t, double);

int main(int argc, char** argv) {
    HMODULE dll = LoadLibraryA("ControlLib.dll");
    if (!dll) {
        fprintf(stderr, "Failed to load ControlLib.dll\n");
        return 1;
    }
    auto pInit = (FnInit)GetProcAddress(dll, "ctlInit");
    auto pClose = (FnClose)GetProcAddress(dll, "ctlClose");
    auto pEnum = (FnEnum)GetProcAddress(dll, "ctlEnumerateDevices");
    auto pProps = (FnProps)GetProcAddress(dll, "ctlGetDeviceProperties");
    auto pTelem = (FnTelem)GetProcAddress(dll, "ctlPowerTelemetryGet");
    auto pOcProps = (FnOcProps)GetProcAddress(dll, "ctlOverclockGetProperties");
    auto pWaiver = (FnWaiver)GetProcAddress(dll, "ctlOverclockWaiverSet");
    auto pReset = (FnReset)GetProcAddress(dll, "ctlOverclockResetToDefault");
    auto pPwrGetV2 = (FnPwrGetV2)GetProcAddress(dll, "ctlOverclockPowerLimitGetV2");
    auto pPwrSetV2 = (FnPwrSetV2)GetProcAddress(dll, "ctlOverclockPowerLimitSetV2");
    auto pPwrGet = (FnPwrGet)GetProcAddress(dll, "ctlOverclockPowerLimitGet");
    auto pPwrSet = (FnPwrSet)GetProcAddress(dll, "ctlOverclockPowerLimitSet");
    auto pFreqGetV2 = (FnFreqGetV2)GetProcAddress(dll, "ctlOverclockGpuFrequencyOffsetGetV2");
    auto pFreqSetV2 = (FnFreqSetV2)GetProcAddress(dll, "ctlOverclockGpuFrequencyOffsetSetV2");
    auto pVoltGetV2 = (FnVoltGetV2)GetProcAddress(dll, "ctlOverclockGpuMaxVoltageOffsetGetV2");
    auto pVoltSetV2 = (FnVoltSetV2)GetProcAddress(dll, "ctlOverclockGpuMaxVoltageOffsetSetV2");
    auto pTempGetV2 = (FnTempGetV2)GetProcAddress(dll, "ctlOverclockTemperatureLimitGetV2");
    auto pTempSetV2 = (FnTempSetV2)GetProcAddress(dll, "ctlOverclockTemperatureLimitSetV2");

    ctl_init_args_t initArgs = {};
    initArgs.Size = sizeof(initArgs);
    initArgs.Version = 0;
    initArgs.AppVersion = CTL_IMPL_VERSION;
    initArgs.flags = 0;
    ctl_api_handle_t api = nullptr;
    ctl_result_t rc = pInit(&initArgs, &api);
    if (rc != CTL_RESULT_SUCCESS) {
        fprintf(stderr, "ctlInit failed: 0x%x\n", (unsigned)rc);
        return 1;
    }

    uint32_t count = 0;
    pEnum(api, &count, nullptr);
    if (count == 0) {
        fprintf(stderr, "No Intel IGCL adapters found\n");
        pClose(api);
        FreeLibrary(dll);
        return 1;
    }
    std::vector<ctl_device_adapter_handle_t> devs(count);
    pEnum(api, &count, devs.data());

    /* Parse optional --device N anywhere in argv */
    int forcedIdx = -1;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--device" || a == "-d") && i + 1 < argc) {
            forcedIdx = atoi(argv[++i]);
        } else {
            args.push_back(a);
        }
    }
    std::string cmd = args.empty() ? "status" : args[0];

    if (cmd == "list") {
        printf("[\n");
        for (uint32_t i = 0; i < count; ++i) {
            ctl_device_adapter_properties_t pr = {};
            pr.Size = sizeof(pr);
            pr.Version = 2;
            if (pProps(devs[i], &pr) == CTL_RESULT_SUCCESS) {
                bool integrated = (pr.graphics_adapter_properties & CTL_ADAPTER_PROPERTIES_FLAG_INTEGRATED) != 0;
                printf("  {\"index\": %u, \"name\": \"%s\", \"pci_device_id\": \"0x%04x\", \"integrated\": %s}%s\n",
                       i, pr.name, (unsigned)pr.pci_device_id, integrated ? "true" : "false",
                       (i + 1 < count) ? "," : "");
            }
        }
        printf("]\n");
        pClose(api);
        FreeLibrary(dll);
        return 0;
    }

    int targetIdx = 0;
    int bestScore = -1;
    std::string targetName;
    for (uint32_t i = 0; i < count; ++i) {
        ctl_device_adapter_properties_t pr = {};
        pr.Size = sizeof(pr);
        pr.Version = 2;
        if (pProps(devs[i], &pr) == CTL_RESULT_SUCCESS) {
            std::string nm = pr.name;
            if (forcedIdx >= 0) {
                if ((int)i == forcedIdx) {
                    targetIdx = (int)i;
                    targetName = nm;
                    bestScore = 1000;
                    break;
                }
                continue;
            }
            int score = 0;
            if (nm.find("Arc") != std::string::npos) score += 50;
            if (!(pr.graphics_adapter_properties & CTL_ADAPTER_PROPERTIES_FLAG_INTEGRATED)) score += 20;
            if (score > bestScore) {
                bestScore = score;
                targetIdx = (int)i;
                targetName = nm;
            }
        }
    }
    if (forcedIdx >= 0 && bestScore < 0) {
        fprintf(stderr, "Device index %d out of range (0..%u)\n", forcedIdx, count - 1);
        pClose(api);
        FreeLibrary(dll);
        return 1;
    }
    ctl_device_adapter_handle_t h = devs[targetIdx];

    if (cmd == "status") {
        int ms = (args.size() >= 2) ? atoi(args[1].c_str()) : 1500;
        if (ms < 200) ms = 200;

        ctl_power_telemetry_t t1 = {}, t2 = {};
        t1.Size = sizeof(t1); t1.Version = 1;
        t2.Size = sizeof(t2); t2.Version = 1;
        ctl_result_t r1 = pTelem(h, &t1);
        Sleep(ms);
        ctl_result_t r2 = pTelem(h, &t2);

        double ts1 = item_val(t1.timeStamp), ts2 = item_val(t2.timeStamp);
        double dt = (ts2 > ts1) ? (ts2 - ts1) : (ms / 1000.0);
        double e_gpu1 = item_val(t1.gpuEnergyCounter), e_gpu2 = item_val(t2.gpuEnergyCounter);
        double e_card1 = item_val(t1.totalCardEnergyCounter), e_card2 = item_val(t2.totalCardEnergyCounter);
        double e_vram1 = item_val(t1.vramEnergyCounter), e_vram2 = item_val(t2.vramEnergyCounter);
        double gpu_w = (t1.gpuEnergyCounter.bSupported && t2.gpuEnergyCounter.bSupported && dt > 0) ? (e_gpu2 - e_gpu1) / dt : -1.0;
        double card_w = (t1.totalCardEnergyCounter.bSupported && t2.totalCardEnergyCounter.bSupported && dt > 0) ? (e_card2 - e_card1) / dt : -1.0;
        double vram_w = (t1.vramEnergyCounter.bSupported && t2.vramEnergyCounter.bSupported && dt > 0) ? (e_vram2 - e_vram1) / dt : -1.0;

        ctl_oc_properties_t ocp = {}; ocp.Size = sizeof(ocp); ocp.Version = 1;
        ctl_result_t rocp = pOcProps ? pOcProps(h, &ocp) : CTL_RESULT_ERROR_UNSUPPORTED_FEATURE;
        if (rocp != CTL_RESULT_SUCCESS && pOcProps) { ocp.Version = 0; rocp = pOcProps(h, &ocp); }

        double curPwrV2 = -1, curPwrV1 = -1, curFreq = 0, curVolt = 0, curTemp = -1;
        if (pPwrGetV2) pPwrGetV2(h, &curPwrV2);
        if (pPwrGet) pPwrGet(h, &curPwrV1);
        if (pFreqGetV2) pFreqGetV2(h, &curFreq);
        if (pVoltGetV2) pVoltGetV2(h, &curVolt);
        if (pTempGetV2) pTempGetV2(h, &curTemp);

        double psu_w = 0.0;
        for (int i = 0; i < CTL_PSU_COUNT; ++i) {
            if (t2.psu[i].bSupported && t2.psu[i].psuType != CTL_PSU_TYPE_PSU_NONE) {
                double p = item_val(t2.psu[i].energyCounter) - item_val(t1.psu[i].energyCounter);
                if (p > 0 && dt > 0) psu_w += p / dt;
            }
        }

        printf("{\n");
        printf("  \"device_name\": \"%s\",\n", targetName.c_str());
        printf("  \"r1\": %u, \"r2\": %u,\n", (unsigned)r1, (unsigned)r2);
        printf("  \"ts1\": %.4f, \"ts2\": %.4f, \"dt_s\": %.4f,\n", ts1, ts2, dt);
        printf("  \"gpu_e1\": %.4f, \"gpu_e2\": %.4f, \"gpu_power_w\": %.2f,\n", e_gpu1, e_gpu2, gpu_w);
        printf("  \"card_e1\": %.4f, \"card_e2\": %.4f, \"total_card_power_w\": %.2f,\n", e_card1, e_card2, card_w);
        printf("  \"vram_power_w\": %.2f, \"psu_power_w\": %.2f,\n", vram_w, psu_w);
        printf("  \"gpu_power_pct\": %.1f,\n", item_val(t2.gpuPowerPercent));
        printf("  \"gpu_temp_c\": %.1f, \"vram_temp_c\": %.1f, \"vr_temp_c\": %.1f,\n",
               item_val(t2.gpuCurrentTemperature), item_val(t2.vramCurrentTemperature), item_val(t2.gpuVrTemp));
        printf("  \"gpu_clock_mhz\": %.1f, \"gpu_eff_clock_mhz\": %.1f, \"vram_clock_mhz\": %.1f, \"vram_eff_mhz\": %.1f,\n",
               item_val(t2.gpuCurrentClockFrequency), item_val(t2.gpuEffectiveClock),
               item_val(t2.vramCurrentClockFrequency), item_val(t2.vramCurrentEffectiveFrequency));
        printf("  \"gpu_voltage_v\": %.4f, \"fan0_rpm\": %.0f, \"fan1_rpm\": %.0f,\n",
               item_val(t2.gpuVoltage), item_val(t2.fanSpeed[0]), item_val(t2.fanSpeed[1]));
        printf("  \"limited\": {\"power\": %s, \"temp\": %s, \"current\": %s, \"voltage\": %s},\n",
               t2.gpuPowerLimited ? "true" : "false", t2.gpuTemperatureLimited ? "true" : "false",
               t2.gpuCurrentLimited ? "true" : "false", t2.gpuVoltageLimited ? "true" : "false");
        printf("  \"oc\": {\n");
        printf("    \"power_limit_v2\": {\"units\": \"%s\", \"min\": %.1f, \"max\": %.1f, \"default\": %.1f, \"current\": %.1f},\n",
               unit_str(ocp.powerLimit.units), ocp.powerLimit.min, ocp.powerLimit.max, ocp.powerLimit.Default, curPwrV2);
        printf("    \"power_limit_v1_mw\": %.1f,\n", curPwrV1);
        printf("    \"freq_offset_mhz\": {\"min\": %.1f, \"max\": %.1f, \"default\": %.1f, \"current\": %.1f},\n",
               ocp.gpuFrequencyOffset.min, ocp.gpuFrequencyOffset.max, ocp.gpuFrequencyOffset.Default, curFreq);
        printf("    \"volt_offset_pct\": {\"min\": %.1f, \"max\": %.1f, \"default\": %.1f, \"current\": %.1f},\n",
               ocp.gpuVoltageOffset.min, ocp.gpuVoltageOffset.max, ocp.gpuVoltageOffset.Default, curVolt);
        printf("    \"temp_limit\": {\"units\": \"%s\", \"min\": %.1f, \"max\": %.1f, \"default\": %.1f, \"current\": %.1f}\n",
               unit_str(ocp.temperatureLimit.units), ocp.temperatureLimit.min, ocp.temperatureLimit.max, ocp.temperatureLimit.Default, curTemp);
        printf("  }\n");
        printf("}\n");
    } else if (cmd == "reset") {
        if (pReset) printf("reset_rc=0x%x\n", (unsigned)pReset(h));
    } else if (cmd == "set") {
        bool doWaiver = false;
        bool hasPwrPct = false, hasPwrMw = false, hasFreq = false, hasVolt = false, hasTemp = false;
        double vPwrPct = 100, vPwrMw = 0, vFreq = 0, vVolt = 0, vTemp = 100;
        for (size_t i = 1; i < args.size(); ++i) {
            const std::string &a = args[i];
            if (a == "--waiver") doWaiver = true;
            else if (a == "--power-pct" && i + 1 < args.size()) { hasPwrPct = true; vPwrPct = atof(args[++i].c_str()); }
            else if (a == "--power-mw" && i + 1 < args.size()) { hasPwrMw = true; vPwrMw = atof(args[++i].c_str()); }
            else if (a == "--freq" && i + 1 < args.size()) { hasFreq = true; vFreq = atof(args[++i].c_str()); }
            else if (a == "--volt" && i + 1 < args.size()) { hasVolt = true; vVolt = atof(args[++i].c_str()); }
            else if (a == "--temp" && i + 1 < args.size()) { hasTemp = true; vTemp = atof(args[++i].c_str()); }
        }
        if (doWaiver && pWaiver) printf("waiver_rc=0x%x\n", (unsigned)pWaiver(h));
        if (hasPwrPct && pPwrSetV2) printf("set_power_pct(%.1f)_rc=0x%x\n", vPwrPct, (unsigned)pPwrSetV2(h, vPwrPct));
        if (hasPwrMw && pPwrSet) printf("set_power_mw(%.1f)_rc=0x%x\n", vPwrMw, (unsigned)pPwrSet(h, vPwrMw));
        if (hasFreq && pFreqSetV2) printf("set_freq(%.1f)_rc=0x%x\n", vFreq, (unsigned)pFreqSetV2(h, vFreq));
        if (hasVolt && pVoltSetV2) printf("set_volt(%.1f)_rc=0x%x\n", vVolt, (unsigned)pVoltSetV2(h, vVolt));
        if (hasTemp && pTempSetV2) printf("set_temp(%.1f)_rc=0x%x\n", vTemp, (unsigned)pTempSetV2(h, vTemp));
    }

    pClose(api);
    FreeLibrary(dll);
    return 0;
}

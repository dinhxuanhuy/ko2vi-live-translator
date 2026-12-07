/*
 * proc_loopback.cpp — Helper siêu nhẹ (~80 KB) bắt âm thanh riêng từng cửa sổ/ứng dụng Windows
 * Sử dụng Microsoft WASAPI Process Loopback API (Windows 10 build 20348+ / Windows 11).
 *
 * Biên dịch (MSVC x64):
 *   cl /nologo /O2 /EHsc /MT native\proc_loopback.cpp /Fe:proc_loopback.exe ole32.lib mmdevapi.lib
 *
 * Sử dụng:
 *   proc_loopback.exe --pid <PID>
 *   -> stderr in: READY 48000 2
 *   -> stdout xuất luồng PCM float32 stereo 48000Hz liên tục (binary)
 */
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NTDDI_VERSION
#define NTDDI_VERSION 0x0A00000A
#endif
#include <windows.h>
#include <mmreg.h>
#include <objbase.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <audioclientactivationparams.h>
#ifndef WAVE_FORMAT_IEEE_FLOAT
#define WAVE_FORMAT_IEEE_FLOAT 0x0003
#endif
#include <io.h>
#include <fcntl.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

class LoopbackCompletionHandler : public IActivateAudioInterfaceCompletionHandler, public IAgileObject {
    std::atomic<LONG> refCount_{1};
    HANDLE doneEvent_;

public:
    HRESULT activateResult = E_FAIL;
    IAudioClient* audioClient = nullptr;

    explicit LoopbackCompletionHandler(HANDLE doneEvent) : doneEvent_(doneEvent) {}

    ~LoopbackCompletionHandler() {
        if (audioClient) {
            audioClient->Release();
            audioClient = nullptr;
        }
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IActivateAudioInterfaceCompletionHandler)) {
            *ppv = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
        } else if (riid == __uuidof(IAgileObject)) {
            *ppv = static_cast<IAgileObject*>(this);
        } else {
            *ppv = nullptr;
            return E_NOINTERFACE;
        }
        AddRef();
        return S_OK;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return static_cast<ULONG>(++refCount_);
    }

    ULONG STDMETHODCALLTYPE Release() override {
        LONG c = --refCount_;
        if (c == 0) delete this;
        return static_cast<ULONG>(c);
    }

    HRESULT STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation* op) override {
        HRESULT hrActivate = E_FAIL;
        IUnknown* unk = nullptr;
        HRESULT hr = op->GetActivateResult(&hrActivate, &unk);
        if (SUCCEEDED(hr) && SUCCEEDED(hrActivate) && unk) {
            hr = unk->QueryInterface(__uuidof(IAudioClient), reinterpret_cast<void**>(&audioClient));
            unk->Release();
            activateResult = hr;
        } else {
            activateResult = FAILED(hr) ? hr : hrActivate;
        }
        SetEvent(doneEvent_);
        return S_OK;
    }
};

int main(int argc, char** argv) {
    DWORD targetPid = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--check") == 0) {
            fprintf(stdout, "proc_loopback_ok\n");
            return 0;
        }
        if (strcmp(argv[i], "--pid") == 0 && i + 1 < argc) {
            targetPid = static_cast<DWORD>(strtoul(argv[++i], nullptr, 10));
        }
    }
    if (targetPid == 0) {
        fprintf(stderr, "ERROR: Thieu --pid <PID>\n");
        return 2;
    }

    _setmode(_fileno(stdout), _O_BINARY);

    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(hr)) {
        fprintf(stderr, "ERROR: CoInitializeEx failed 0x%08lX\n", static_cast<unsigned long>(hr));
        return 3;
    }

    HANDLE doneEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto* handler = new LoopbackCompletionHandler(doneEvent);

    AUDIOCLIENT_ACTIVATION_PARAMS actParams = {};
    actParams.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
    actParams.ProcessLoopbackParams.TargetProcessId = targetPid;
    actParams.ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;

    PROPVARIANT prop = {};
    prop.vt = VT_BLOB;
    prop.blob.cbSize = sizeof(actParams);
    prop.blob.pBlobData = reinterpret_cast<BYTE*>(&actParams);

    IActivateAudioInterfaceAsyncOperation* asyncOp = nullptr;
    hr = ActivateAudioInterfaceAsync(
        VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
        __uuidof(IAudioClient),
        &prop,
        handler,
        &asyncOp
    );
    if (FAILED(hr)) {
        fprintf(stderr, "ERROR: ActivateAudioInterfaceAsync failed 0x%08lX (can Windows 10 21H2+ / Windows 11)\n", static_cast<unsigned long>(hr));
        handler->Release();
        CloseHandle(doneEvent);
        CoUninitialize();
        return 4;
    }

    WaitForSingleObject(doneEvent, 10000);
    if (asyncOp) asyncOp->Release();
    CloseHandle(doneEvent);

    if (FAILED(handler->activateResult) || !handler->audioClient) {
        fprintf(stderr, "ERROR: ActivateCompleted failed 0x%08lX\n", static_cast<unsigned long>(handler->activateResult));
        handler->Release();
        CoUninitialize();
        return 5;
    }

    IAudioClient* client = handler->audioClient;
    client->AddRef();
    handler->Release();

    // Dinh dang chuan float32 stereo 48kHz (ho tro tren moi may Windows 10/11)
    const DWORD sampleRate = 48000;
    const WORD channels = 2;
    WAVEFORMATEX wfx = {};
    wfx.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
    wfx.nChannels = channels;
    wfx.nSamplesPerSec = sampleRate;
    wfx.wBitsPerSample = 32;
    wfx.nBlockAlign = channels * (wfx.wBitsPerSample / 8);
    wfx.nAvgBytesPerSec = sampleRate * wfx.nBlockAlign;
    wfx.cbSize = 0;

    HANDLE sampleEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    DWORD flags = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
    hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 2000000, 0, &wfx, nullptr);
    if (FAILED(hr)) {
        flags |= AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 2000000, 0, &wfx, nullptr);
    }
    if (FAILED(hr)) {
        fprintf(stderr, "ERROR: IAudioClient::Initialize failed 0x%08lX\n", static_cast<unsigned long>(hr));
        CloseHandle(sampleEvent);
        client->Release();
        CoUninitialize();
        return 6;
    }

    hr = client->SetEventHandle(sampleEvent);
    if (FAILED(hr)) {
        fprintf(stderr, "ERROR: SetEventHandle failed 0x%08lX\n", static_cast<unsigned long>(hr));
        CloseHandle(sampleEvent);
        client->Release();
        CoUninitialize();
        return 7;
    }

    IAudioCaptureClient* capture = nullptr;
    hr = client->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(&capture));
    if (FAILED(hr) || !capture) {
        fprintf(stderr, "ERROR: GetService(IAudioCaptureClient) failed 0x%08lX\n", static_cast<unsigned long>(hr));
        CloseHandle(sampleEvent);
        client->Release();
        CoUninitialize();
        return 8;
    }

    hr = client->Start();
    if (FAILED(hr)) {
        fprintf(stderr, "ERROR: IAudioClient::Start failed 0x%08lX\n", static_cast<unsigned long>(hr));
        capture->Release();
        CloseHandle(sampleEvent);
        client->Release();
        CoUninitialize();
        return 9;
    }

    fprintf(stderr, "READY %lu %u\n", static_cast<unsigned long>(sampleRate), static_cast<unsigned int>(channels));
    fflush(stderr);

    std::vector<float> zeroBuf;
    bool running = true;
    while (running) {
        WaitForSingleObject(sampleEvent, 100);
        UINT32 packetFrames = 0;
        while (SUCCEEDED(capture->GetNextPacketSize(&packetFrames)) && packetFrames > 0) {
            BYTE* data = nullptr;
            UINT32 numFrames = 0;
            DWORD bufFlags = 0;
            hr = capture->GetBuffer(&data, &numFrames, &bufFlags, nullptr, nullptr);
            if (hr == AUDCLNT_E_DEVICE_INVALIDATED) {
                running = false;
                break;
            }
            if (FAILED(hr)) break;

            if (numFrames > 0) {
                size_t totalFloats = static_cast<size_t>(numFrames) * channels;
                size_t written = 0;
                if (bufFlags & AUDCLNT_BUFFERFLAGS_SILENT) {
                    if (zeroBuf.size() < totalFloats) zeroBuf.assign(totalFloats, 0.0f);
                    written = fwrite(zeroBuf.data(), sizeof(float), totalFloats, stdout);
                } else if (data) {
                    written = fwrite(data, sizeof(float), totalFloats, stdout);
                }
                if (written < totalFloats) {
                    running = false; // stdout pipe da dong tu phia Python
                } else {
                    fflush(stdout);
                }
            }
            capture->ReleaseBuffer(numFrames);
            if (!running) break;
        }
    }

    client->Stop();
    capture->Release();
    CloseHandle(sampleEvent);
    client->Release();
    CoUninitialize();
    return 0;
}

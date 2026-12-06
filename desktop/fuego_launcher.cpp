// Fuego Windows Desktop UI Launcher (Native Win32, Zero Dependencies)
// Starts the local Fuego / openLLMchat backend if not already running and opens the UI in Edge App Mode.

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <string>
#include <vector>

#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "user32.lib")

static bool is_port_open(int port) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    bool ok = (connect(s, (sockaddr*)&addr, sizeof(addr)) == 0);
    closesocket(s);
    return ok;
}

static bool file_exists(const std::wstring& path) {
    DWORD attr = GetFileAttributesW(path.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY));
}

static std::wstring find_server_script(const std::wstring& exe_dir) {
    std::vector<std::wstring> candidates = {
        exe_dir + L"\\openLLMchat\\server.py",
        exe_dir + L"\\..\\openLLMchat\\server.py",
        L"C:\\projects\\flow_tts\\openLLMchat\\server.py",
    };
    for (const auto& c : candidates) {
        if (file_exists(c)) return c;
    }
    return L"";
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);

    wchar_t exe_buf[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
    std::wstring exe_path(exe_buf);
    size_t pos = exe_path.find_last_of(L"\\/");
    std::wstring exe_dir = (pos != std::wstring::npos) ? exe_path.substr(0, pos) : L".";

    const int PORT = 8000;
    if (!is_port_open(PORT)) {
        std::wstring script = find_server_script(exe_dir);
        if (script.empty()) {
            MessageBoxW(
                nullptr,
                L"Fuego sunucu dosyasi (openLLMchat\\server.py) bulunamadi.\n"
                L"Lutfen Fuego.exe dosyasini proje klasorunun icine koyun veya python ile server.py'yi baslatin.",
                L"Fuego Desktop UI",
                MB_OK | MB_ICONWARNING
            );
            WSACleanup();
            return 1;
        }
        std::wstring cmd = L"python \"" + script + L"\" --port 8000";
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> cmd_mut(cmd.begin(), cmd.end());
        cmd_mut.push_back(L'\0');

        if (!CreateProcessW(nullptr, cmd_mut.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            MessageBoxW(nullptr, L"Python arka ucu baslatilamadi. Python kurulu oldugundan emin olun.", L"Fuego Desktop UI", MB_OK | MB_ICONERROR);
            WSACleanup();
            return 1;
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);

        for (int i = 0; i < 60; ++i) {
            if (is_port_open(PORT)) break;
            Sleep(250);
        }
    }

    // Launch in Microsoft Edge App Mode for native desktop window experience
    HINSTANCE res = ShellExecuteW(nullptr, L"open", L"msedge.exe", L"--app=http://127.0.0.1:8000", nullptr, SW_SHOWNORMAL);
    if ((INT_PTR)res <= 32) {
        ShellExecuteW(nullptr, L"open", L"http://127.0.0.1:8000", nullptr, nullptr, SW_SHOWNORMAL);
    }

    WSACleanup();
    return 0;
}

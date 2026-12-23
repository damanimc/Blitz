#include "process.hpp"

#include <algorithm>
#include <array>

namespace blitz::desktop {
namespace {

void release(HANDLE& handle) {
    if (handle && handle != INVALID_HANDLE_VALUE)
        CloseHandle(handle);
    handle = nullptr;
}

}

std::wstring quote_argument(const std::wstring& argument) {
    std::wstring quoted = L"\"";
    std::size_t slashes = 0;
    for (const wchar_t c : argument) {
        if (c == L'\\') {
            ++slashes;
        } else {
            quoted.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
            quoted += c;
            slashes = 0;
        }
    }
    quoted.append(2 * slashes, L'\\');
    return quoted + L'"';
}

std::wstring wide(const std::string& value) {
    const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), int(value.size()), nullptr, 0);
    std::wstring result(size, L'\0');
    if (size)
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), int(value.size()), result.data(), size);
    return result;
}

std::string utf8(const std::wstring& value) {
    const int size = WideCharToMultiByte(CP_UTF8, 0, value.data(), int(value.size()), nullptr, 0, nullptr, nullptr);
    std::string result(size, '\0');
    if (size)
        WideCharToMultiByte(CP_UTF8, 0, value.data(), int(value.size()), result.data(), size, nullptr, nullptr);
    return result;
}

Process::~Process() {
    stop();
    close();
}

bool Process::start(const std::filesystem::path& executable, const std::vector<std::wstring>& args) {
    if (running())
        return false;
    log_.clear();
    exit_code_ = 0;

    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE write_pipe{};
    HANDLE input{};
    auto fail = [&](const char* action) {
        const auto error = GetLastError();
        log_ = std::string(action) + " failed with Windows error " + std::to_string(error) + ".";
        release(input);
        release(write_pipe);
        close();
        return false;
    };

    if (!CreatePipe(&stdout_, &write_pipe, &inheritable, 0) ||
        !SetHandleInformation(stdout_, HANDLE_FLAG_INHERIT, 0))
        return fail("Creating the output pipe");

    input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inheritable,
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (input == INVALID_HANDLE_VALUE)
        return fail("Opening the process input");
    job_ = CreateJobObjectW(nullptr, nullptr);
    if (!job_)
        return fail("Creating the process job");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
        return fail("Configuring the process job");

    std::wstring command = quote_argument(executable.wstring());
    for (const auto& argument : args)
        command += L" " + quote_argument(argument);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = input;
    startup.hStdOutput = startup.hStdError = write_pipe;
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, executable.parent_path().c_str(),
                        &startup, &child))
        return fail("Starting the Blitz CLI");
    process_ = child.hProcess;
    if (!AssignProcessToJobObject(job_, process_) || ResumeThread(child.hThread) == DWORD(-1)) {
        const auto error = GetLastError();
        TerminateProcess(process_, 1);
        release(child.hThread);
        SetLastError(error);
        return fail("Starting the process job");
    }
    release(child.hThread);
    release(input);
    release(write_pipe);
    return true;
}

bool Process::poll() {
    if (!running())
        return false;
    drain();
    if (WaitForSingleObject(process_, 0) != WAIT_OBJECT_0)
        return false;
    drain();
    GetExitCodeProcess(process_, &exit_code_);
    close();
    return true;
}

void Process::drain() {
    std::array<char, 4096> buffer;
    DWORD available{};
    for (int read = 0; read < 16 &&
         PeekNamedPipe(stdout_, nullptr, 0, nullptr, &available, nullptr) && available; ++read) {
        DWORD count{};
        if (!ReadFile(stdout_, buffer.data(), std::min(DWORD(buffer.size()), available), &count, nullptr) || !count)
            break;
        log_.append(buffer.data(), count);
    }
    constexpr std::size_t max_log_bytes = 64 * 1024;
    if (log_.size() > max_log_bytes) {
        const auto next_line = log_.find('\n', log_.size() - max_log_bytes);
        log_.erase(0, next_line == std::string::npos ? log_.size() - max_log_bytes : next_line + 1);
    }
}

void Process::stop() {
    if (job_)
        TerminateJobObject(job_, ERROR_CANCELLED);
}

void Process::close() {
    release(process_);
    release(stdout_);
    release(job_);
}

}

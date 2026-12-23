#include "render_session.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <iomanip>
#include <locale>
#include <sstream>

namespace blitz::desktop {
namespace {

void release(HANDLE& handle) {
    if (handle && handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    handle = nullptr;
}

std::wstring quote(const std::wstring& argument) {
    std::wstring result = L"\"";
    std::size_t slashes = 0;
    for (wchar_t ch : argument) {
        if (ch == L'\\') { ++slashes; continue; }
        result.append(ch == L'"' ? 2*slashes+1 : slashes, L'\\');
        slashes = 0;
        result += ch;
    }
    result.append(2*slashes,L'\\');
    return result+L'"';
}

}

RenderSession::~RenderSession() { stop(); }

bool RenderSession::start(const std::filesystem::path& executable, const std::filesystem::path& cameras,
                          const std::filesystem::path& scene) {
    const auto program = std::filesystem::absolute(executable);
    std::wstring command = quote(program.wstring())+L" render-interactive "+
                           quote(std::filesystem::absolute(cameras).wstring())+L" "+
                           quote(std::filesystem::absolute(scene).wstring());
    return launch(program, std::move(command));
}

bool RenderSession::start_edit(const std::filesystem::path& executable, const std::wstring& cameras_or_dash,
                               const std::filesystem::path& scene, const std::wstring& backend,
                               const std::filesystem::path& python_exe) {
    const auto program = std::filesystem::absolute(executable);
    const std::wstring cam_arg = (cameras_or_dash == L"-")
        ? L"-"
        : std::filesystem::absolute(std::filesystem::path(cameras_or_dash)).wstring();
    std::wstring command = quote(program.wstring()) + L" edit-interactive " +
                           quote(cam_arg) + L" " +
                           quote(std::filesystem::absolute(scene).wstring());
    if (!backend.empty())
        command += L" --backend " + quote(backend);
    if (!python_exe.empty())
        command += L" --python " + quote(std::filesystem::absolute(python_exe).wstring());
    return launch(program, std::move(command));
}

void RenderSession::set_optics(std::string json_line) {
    json_line.erase(std::remove(json_line.begin(), json_line.end(), '\n'), json_line.end());
    json_line.erase(std::remove(json_line.begin(), json_line.end(), '\r'), json_line.end());
    if (json_line == last_optics_) return;
    pending_optics_ = std::move(json_line);
}

bool RenderSession::launch(const std::filesystem::path& program, std::wstring command) {
    stop();
    error_.clear();
    ready_ = busy_ = false;
    incoming_.clear(); diagnostics_.clear(); frame_.reset();
    payload_bytes_ = 0;
    SECURITY_ATTRIBUTES security{sizeof(security),nullptr,TRUE};
    HANDLE child_input{}, child_output{}, child_error{};
    auto fail = [&](const char* action) {
        error_ = std::string(action)+" failed with Windows error "+std::to_string(GetLastError());
        release(child_input); release(child_output); release(child_error);
        stop();
        return false;
    };
    if (!CreatePipe(&child_input,&input_,&security,0) ||
        !CreatePipe(&output_,&child_output,&security,0) ||
        !CreatePipe(&errors_,&child_error,&security,0) ||
        !SetHandleInformation(input_,HANDLE_FLAG_INHERIT,0) ||
        !SetHandleInformation(output_,HANDLE_FLAG_INHERIT,0) ||
        !SetHandleInformation(errors_,HANDLE_FLAG_INHERIT,0))
        return fail("Creating render pipes");
    job_ = CreateJobObjectW(nullptr,nullptr);
    if (!job_) return fail("Creating render job");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job_,JobObjectExtendedLimitInformation,&limits,sizeof(limits)))
        return fail("Configuring render job");
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = child_input;
    startup.hStdOutput = child_output;
    startup.hStdError = child_error;
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(program.c_str(),command.data(),nullptr,nullptr,TRUE,
                        CREATE_NO_WINDOW|CREATE_SUSPENDED,nullptr,program.parent_path().c_str(),
                        &startup,&child))
        return fail("Starting render session");
    process_ = child.hProcess;
    if (!AssignProcessToJobObject(job_,process_) || ResumeThread(child.hThread) == DWORD(-1)) {
        const auto code = GetLastError();
        TerminateProcess(process_,1);
        release(child.hThread);
        SetLastError(code);
        return fail("Starting render job");
    }
    release(child.hThread);
    release(child_input); release(child_output); release(child_error);
    return true;
}

void RenderSession::close() {
    release(input_); release(output_); release(errors_);
    release(process_); release(job_);
    ready_ = busy_ = false;
}

void RenderSession::stop() {
    if (job_) TerminateJobObject(job_,ERROR_CANCELLED);
    close();
    incoming_.clear(); diagnostics_.clear(); frame_.reset();
    pending_optics_.clear();
    last_optics_.clear();
    payload_bytes_ = 0;
}

void RenderSession::drain(HANDLE pipe, std::vector<unsigned char>& buffer, std::size_t budget) {
    if (!pipe) return;
    std::array<unsigned char,65536> block;
    DWORD available{}, count{};
    while (budget && PeekNamedPipe(pipe,nullptr,0,nullptr,&available,nullptr) && available) {
        const auto amount = DWORD(std::min<std::size_t>({budget,available,block.size()}));
        if (!ReadFile(pipe,block.data(),amount,&count,nullptr) || !count) break;
        buffer.insert(buffer.end(),block.begin(),block.begin()+count);
        budget -= count;
    }
}

void RenderSession::parse() {
    for (;;) {
        if (payload_bytes_) {
            if (incoming_.size() < payload_bytes_) return;
            Frame complete;
            complete.id = payload_id_;
            complete.width = payload_width_;
            complete.height = payload_height_;
            complete.rgba.resize(std::size_t(payload_width_)*payload_height_*4);
            for (std::size_t i = 0; i < std::size_t(payload_width_)*payload_height_; ++i) {
                complete.rgba[4*i] = incoming_[3*i];
                complete.rgba[4*i+1] = incoming_[3*i+1];
                complete.rgba[4*i+2] = incoming_[3*i+2];
                complete.rgba[4*i+3] = 255;
            }
            incoming_.erase(incoming_.begin(),incoming_.begin()+payload_bytes_);
            payload_bytes_ = 0;
            frame_ = std::move(complete);
            busy_ = false;
            continue;
        }
        const auto newline = std::find(incoming_.begin(),incoming_.end(),'\n');
        if (newline == incoming_.end()) {
            if (incoming_.size() > 512) { error_ = "Invalid interactive render header"; stop(); }
            return;
        }
        const std::string line(incoming_.begin(),newline);
        incoming_.erase(incoming_.begin(),newline+1);
        if (line.rfind("READY ",0) == 0) {
            ready_ = true;
            continue;
        }
        if (line.rfind("ERROR ",0) == 0) {
            error_ = line;
            busy_ = false;
            continue;
        }
        std::istringstream header(line);
        std::string kind, extra;
        std::size_t length{};
        if (!(header >> kind >> payload_id_ >> payload_width_ >> payload_height_ >> length) ||
            kind != "FRAME" || (header >> extra) || payload_id_ != requested_ ||
            payload_width_ < 1 || payload_width_ > 4096 || payload_height_ < 1 || payload_height_ > 4096 ||
            length != std::size_t(payload_width_)*payload_height_*3) {
            error_ = "Invalid interactive render response";
            stop();
            return;
        }
        payload_bytes_ = length;
    }
}

void RenderSession::poll() {
    if (!running()) return;
    drain(output_,incoming_,8*1024*1024);
    drain(errors_,diagnostics_,64*1024);
    if (diagnostics_.size() > 4096)
        diagnostics_.erase(diagnostics_.begin(),diagnostics_.end()-4096);
    parse();
    if (!running()) return;
    if (WaitForSingleObject(process_,0) == WAIT_OBJECT_0) {
        DWORD code{};
        GetExitCodeProcess(process_,&code);
        if (code && error_.empty())
            error_ = diagnostics_.empty() ? "Interactive renderer exited" :
                std::string(diagnostics_.begin(),diagnostics_.end());
        close();
    }
}

bool RenderSession::request(std::uint64_t id, int view, double time, double yaw, double pitch,
                            double distance, double pan_x, double pan_y, double dolly, int renderer,
                            double roll, double fov) {
    if (!ready_ || busy_ || !running()) return false;
    std::ostringstream command;
    command.imbue(std::locale::classic());
    if (!pending_optics_.empty()) {
        command << "OPTICS " << pending_optics_ << '\n';
        last_optics_ = std::move(pending_optics_);
        pending_optics_.clear();
    }
    command << std::setprecision(17) << "R " << id << ' ' << view << ' ' << time << ' '
            << yaw << ' ' << pitch << ' ' << distance << ' ' << pan_x << ' ' << pan_y << ' '
            << dolly << ' ' << renderer << ' ' << roll << ' ' << fov << '\n';
    const auto bytes = command.str();
    DWORD written{};
    if (!WriteFile(input_,bytes.data(),DWORD(bytes.size()),&written,nullptr) || written != bytes.size()) {
        error_ = "Cannot send interactive render request";
        stop();
        return false;
    }
    requested_ = id;
    busy_ = true;
    return true;
}

std::optional<RenderSession::Frame> RenderSession::take_frame() {
    auto result = std::move(frame_);
    frame_.reset();
    return result;
}

}

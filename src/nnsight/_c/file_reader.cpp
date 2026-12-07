/**
 * Multi-threaded file reader for fast safetensors loading.
 *
 * Provides a C++ thread pool that executes pread() calls concurrently,
 * writing directly into caller-provided buffers (e.g., numpy arrays or
 * torch tensor storage).  GIL is released during wait operations so
 * Python consumer threads are not blocked.
 *
 * Modeled after:
 *   - Run:AI model streamer (ThreadPool + Deque + work queue)
 *   - fastsafetensors (submit/wait pattern + pybind11 GIL release)
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace py = pybind11;

// ============================================================================
// Data types
// ============================================================================

struct ReadRequest {
    int fd;
    char* dst;
    int64_t offset;
    int64_t length;
    int req_id;
};

struct ReadResult {
    bool success;
    std::string error_msg;
};

// ============================================================================
// FileReader — thread pool with submit/wait pattern
// ============================================================================

class FileReader {
public:
    explicit FileReader(unsigned num_threads)
        : _stopped(false), _next_id(1)
    {
        _threads.reserve(num_threads);
        for (unsigned i = 0; i < num_threads; ++i) {
            _threads.emplace_back(&FileReader::_worker, this);
        }
    }

    ~FileReader() {
        shutdown();
    }

    // -- File operations ------------------------------------------------------

    int open_file(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error(
                "Failed to open file: " + path + " (" + std::strerror(errno) + ")");
        }
        return fd;
    }

    void close_file(int fd) {
        if (fd >= 0) ::close(fd);
    }

    // -- Submit / wait --------------------------------------------------------

    int submit_read(int fd, uintptr_t dst, int64_t offset, int64_t length) {
        int id = _next_id.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(_queue_mutex);
            _queue.push_back(ReadRequest{
                fd, reinterpret_cast<char*>(dst), offset, length, id});
        }
        _queue_cv.notify_one();
        return id;
    }

    void wait(int req_id) {
        std::unique_lock<std::mutex> lock(_results_mutex);
        _results_cv.wait(lock, [this, req_id] {
            return _results.count(req_id) > 0;
        });
        auto it = _results.find(req_id);
        ReadResult result = std::move(it->second);
        _results.erase(it);
        if (!result.success) {
            throw std::runtime_error(result.error_msg);
        }
    }

    void wait_all(const std::vector<int>& req_ids) {
        for (int id : req_ids) {
            // Release results_mutex between waits so other threads can post
            wait(id);
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(_queue_mutex);
            _stopped = true;
        }
        _queue_cv.notify_all();
        for (auto& t : _threads) {
            if (t.joinable()) t.join();
        }
        _threads.clear();
    }

private:
    // -- Worker thread --------------------------------------------------------

    void _worker() {
        while (true) {
            ReadRequest req;
            {
                std::unique_lock<std::mutex> lock(_queue_mutex);
                _queue_cv.wait(lock, [this] {
                    return !_queue.empty() || _stopped;
                });
                if (_stopped && _queue.empty()) return;
                req = std::move(_queue.front());
                _queue.pop_front();
            }
            _execute(std::move(req));
        }
    }

    void _execute(ReadRequest req) {
        ReadResult result;
        result.success = true;

        char* dst = req.dst;
        int64_t remaining = req.length;
        int64_t file_offset = req.offset;

        while (remaining > 0) {
            ssize_t n = ::pread(req.fd, dst, remaining, file_offset);
            if (n < 0) {
                if (errno == EINTR) continue;
                result.success = false;
                result.error_msg = "pread failed at offset " +
                    std::to_string(file_offset) + ": " + std::strerror(errno);
                break;
            }
            if (n == 0) {
                result.success = false;
                result.error_msg = "Unexpected EOF at offset " +
                    std::to_string(file_offset) + " (" +
                    std::to_string(remaining) + " bytes remaining)";
                break;
            }
            dst += n;
            file_offset += n;
            remaining -= n;
        }

        {
            std::lock_guard<std::mutex> lock(_results_mutex);
            _results[req.req_id] = std::move(result);
        }
        _results_cv.notify_all();
    }

    // -- Members --------------------------------------------------------------

    std::deque<ReadRequest> _queue;
    std::mutex _queue_mutex;
    std::condition_variable _queue_cv;

    std::unordered_map<int, ReadResult> _results;
    std::mutex _results_mutex;
    std::condition_variable _results_cv;

    std::vector<std::thread> _threads;
    std::atomic<int> _next_id;
    bool _stopped;
};

// ============================================================================
// pybind11 module
// ============================================================================

PYBIND11_MODULE(_file_reader, m) {
    m.doc() = "Multi-threaded file reader for fast safetensors loading";

    py::class_<FileReader>(m, "FileReader")
        .def(py::init<unsigned>(), py::arg("num_threads") = 8)

        .def("open_file", &FileReader::open_file, py::arg("path"))
        .def("close_file", &FileReader::close_file, py::arg("fd"))

        .def("submit_read",
            [](FileReader& self, int fd, uintptr_t dst,
               int64_t offset, int64_t length) {
                // GIL released — C++ can enqueue without blocking Python
                py::gil_scoped_release release;
                return self.submit_read(fd, dst, offset, length);
            },
            py::arg("fd"), py::arg("dst"),
            py::arg("offset"), py::arg("length"))

        .def("wait",
            [](FileReader& self, int req_id) {
                // GIL released — CRITICAL for allowing HF consumer threads
                // to run while this thread blocks on IO completion
                py::gil_scoped_release release;
                self.wait(req_id);
            },
            py::arg("req_id"))

        .def("wait_all",
            [](FileReader& self, const std::vector<int>& req_ids) {
                py::gil_scoped_release release;
                self.wait_all(req_ids);
            },
            py::arg("req_ids"))

        .def("shutdown", &FileReader::shutdown);
}

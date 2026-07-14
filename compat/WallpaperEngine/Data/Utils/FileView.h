#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <ios>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <streambuf>
#include <utility>

#if defined(__APPLE__) || defined(__linux__) || defined(__unix__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace WallpaperEngine::Data::Utils {

// An immutable, contiguous byte range whose owner keeps the backing storage
// alive. Package adapters use a page-aligned mmap owner while exposing only
// the exact file-entry subrange, so consumers cannot read into the next entry.
struct ReadOnlyFileView {
    std::shared_ptr<const void> owner;
    const char* data = nullptr;
    size_t size = 0;

    [[nodiscard]] explicit operator bool() const noexcept {
        return data != nullptr;
    }
};

namespace detail {

#if defined(__APPLE__) || defined(__linux__) || defined(__unix__)
class MappedFileRegion final {
  public:
    MappedFileRegion(void* address, size_t length) noexcept
        : m_address(address), m_length(length) {}

    ~MappedFileRegion() {
        if (m_address != MAP_FAILED && m_address != nullptr && m_length > 0) {
            ::munmap(m_address, m_length);
        }
    }

    MappedFileRegion(const MappedFileRegion&) = delete;
    MappedFileRegion& operator=(const MappedFileRegion&) = delete;

    [[nodiscard]] const char* data() const noexcept {
        return static_cast<const char*>(m_address);
    }

  private:
    void* m_address = MAP_FAILED;
    size_t m_length = 0;
};
#endif

} // namespace detail

// Maps exactly one logical file slice. The actual mmap is page-aligned, but
// ReadOnlyFileView exposes only [offset, offset + length). The descriptor is
// closed immediately after mmap; the mapping itself owns the lifetime.
inline std::optional<ReadOnlyFileView> mapReadOnlyFileSlice(
    const std::filesystem::path& path,
    uint64_t offset,
    uint64_t length) {
#if defined(__APPLE__) || defined(__linux__) || defined(__unix__)
    if (length > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        length > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        return std::nullopt;
    }

    const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) return std::nullopt;

    struct stat status {};
    if (::fstat(descriptor, &status) != 0 || status.st_size < 0) {
        ::close(descriptor);
        return std::nullopt;
    }
    const uint64_t fileSize = static_cast<uint64_t>(status.st_size);
    if (offset > fileSize || length > fileSize - offset) {
        ::close(descriptor);
        return std::nullopt;
    }

    if (length == 0) {
        ::close(descriptor);
        static const char kEmpty = '\0';
        return ReadOnlyFileView{nullptr, &kEmpty, 0};
    }

    const long rawPageSize = ::sysconf(_SC_PAGESIZE);
    if (rawPageSize <= 0) {
        ::close(descriptor);
        return std::nullopt;
    }
    const uint64_t pageSize = static_cast<uint64_t>(rawPageSize);
    const uint64_t alignedOffset = offset - (offset % pageSize);
    const uint64_t prefix = offset - alignedOffset;
    if (length > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - prefix ||
        alignedOffset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        ::close(descriptor);
        return std::nullopt;
    }
    const size_t mappedLength = static_cast<size_t>(prefix + length);
    void* address = ::mmap(nullptr,
                           mappedLength,
                           PROT_READ,
                           MAP_PRIVATE,
                           descriptor,
                           static_cast<off_t>(alignedOffset));
    ::close(descriptor);
    if (address == MAP_FAILED) return std::nullopt;

    auto region = std::make_shared<detail::MappedFileRegion>(address, mappedLength);
    const char* bytes = region->data() + static_cast<size_t>(prefix);
    return ReadOnlyFileView{std::move(region), bytes, static_cast<size_t>(length)};
#else
    (void)path;
    (void)offset;
    (void)length;
    return std::nullopt;
#endif
}

inline std::optional<ReadOnlyFileView> mapReadOnlyFile(
    const std::filesystem::path& path) {
    std::error_code error;
    const uintmax_t size = std::filesystem::file_size(path, error);
    if (error || size > std::numeric_limits<uint64_t>::max()) return std::nullopt;
    return mapReadOnlyFileSlice(path, 0, static_cast<uint64_t>(size));
}

// std::istream facade over an immutable view. It owns the view and supports
// bounded input seeks without allocating or copying the mapped bytes.
class FileViewStream final : public std::istream, private std::streambuf {
  public:
    explicit FileViewStream(ReadOnlyFileView view)
        : std::istream(this), m_view(std::move(view)) {
        char* begin = const_cast<char*>(m_view.data);
        this->setg(begin, begin, begin + m_view.size);
    }

  private:
    pos_type seekoff(off_type offset,
                     std::ios_base::seekdir direction,
                     std::ios_base::openmode mode) override {
        if ((mode & std::ios_base::in) == 0 || !this->eback()) return pos_type(off_type(-1));

        const off_type current = this->gptr() - this->eback();
        off_type base = 0;
        if (direction == std::ios_base::beg) base = 0;
        else if (direction == std::ios_base::cur) base = current;
        else if (direction == std::ios_base::end) base = static_cast<off_type>(m_view.size);
        else return pos_type(off_type(-1));

        off_type target = 0;
        if (offset >= 0) {
            if (base > std::numeric_limits<off_type>::max() - offset) {
                return pos_type(off_type(-1));
            }
            target = base + offset;
        } else {
            if (offset == std::numeric_limits<off_type>::min()) {
                return pos_type(off_type(-1));
            }
            const off_type magnitude = -offset;
            if (magnitude > base) return pos_type(off_type(-1));
            target = base - magnitude;
        }
        if (target < 0 || static_cast<uint64_t>(target) > m_view.size) {
            return pos_type(off_type(-1));
        }
        char* begin = this->eback();
        this->setg(begin, begin + target, begin + m_view.size);
        return pos_type(target);
    }

    pos_type seekpos(pos_type position, std::ios_base::openmode mode) override {
        return this->seekoff(static_cast<off_type>(position), std::ios_base::beg, mode);
    }

    ReadOnlyFileView m_view;
};

} // namespace WallpaperEngine::Data::Utils

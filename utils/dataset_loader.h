#pragma once

#include "../tensor/tensor.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <gdiplus.h>
#pragma comment(lib, "gdiplus.lib")
#endif

struct Dataset {
    Tensor X;
    Tensor Y;
    std::vector<std::string> class_names;
};

class IDatasetLoader {
public:
    virtual ~IDatasetLoader() = default;
    virtual bool load(Dataset& out) const = 0;
};

class CSVLoader final : public IDatasetLoader {
private:
    std::string csv_path;
    bool has_header;

public:
    explicit CSVLoader(std::string path, bool has_header = true)
        : csv_path(std::move(path)),
          has_header(has_header)
    {
    }

    bool load(Dataset& out) const override
    {
        std::ifstream f(csv_path);
        if (!f) {
            return false;
        }

        std::string line;
        if (has_header && !std::getline(f, line)) {
            return false;
        }

        std::vector<std::vector<float>> features;
        std::vector<int> labels;

        while (std::getline(f, line)) {
            if (line.empty()) {
                continue;
            }

            std::stringstream ss(line);
            std::string token;
            std::vector<float> row;
            while (std::getline(ss, token, ',')) {
                if (!token.empty() && token.back() == '\r') {
                    token.pop_back();
                }
                row.push_back(std::stof(token));
            }

            if (row.size() < 2) {
                return false;
            }

            const int label = static_cast<int>(row.back());
            row.pop_back();
            features.push_back(std::move(row));
            labels.push_back(label);
        }

        if (features.empty()) {
            return false;
        }

        const int n = static_cast<int>(features.size());
        const int d = static_cast<int>(features[0].size());

        int classes = 0;
        for (int y : labels) {
            if (y + 1 > classes) {
                classes = y + 1;
            }
        }
        if (classes <= 0) {
            return false;
        }

        out.X = Tensor({n, d});
        out.Y = Tensor({n, classes});
        out.class_names.clear();
        for (int c = 0; c < classes; ++c) {
            out.class_names.push_back("class_" + std::to_string(c));
        }

        for (int i = 0; i < n; ++i) {
            if (static_cast<int>(features[i].size()) != d) {
                return false;
            }
            for (int j = 0; j < d; ++j) {
                out.X.data[i * d + j] = features[i][j];
            }
            for (int c = 0; c < classes; ++c) {
                out.Y.data[i * classes + c] = 0.0f;
            }
            out.Y.data[i * classes + labels[i]] = 1.0f;
        }

        return true;
    }
};

class ImageFolderLoader final : public IDatasetLoader {
private:
    std::string root;
    int target_h;
    int target_w;

    static bool is_image_ext(const std::filesystem::path& p)
    {
        const std::string ext = p.extension().string();
        std::string e;
        e.reserve(ext.size());
        for (char ch : ext) {
            e.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
        return e == ".pgm" || e == ".ppm" ||
               e == ".png" || e == ".jpg" || e == ".jpeg" ||
               e == ".bmp";
    }

#if defined(_WIN32)
    static bool decode_with_gdiplus(const std::string& path,
                                    int expected_h,
                                    int expected_w,
                                    std::vector<float>& out)
    {
        static ULONG_PTR token = 0;
        static bool initialized = false;
        if (!initialized) {
            Gdiplus::GdiplusStartupInput input;
            if (Gdiplus::GdiplusStartup(&token, &input, nullptr) != Gdiplus::Ok) {
                return false;
            }
            initialized = true;
        }

        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            return false;
        }

        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);

        Gdiplus::Bitmap bmp(wpath.c_str());
        if (bmp.GetLastStatus() != Gdiplus::Ok) {
            return false;
        }

        const int w = static_cast<int>(bmp.GetWidth());
        const int h = static_cast<int>(bmp.GetHeight());
        if (w != expected_w || h != expected_h) {
            return false;
        }

        out.assign(h * w, 0.0f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                Gdiplus::Color c;
                if (bmp.GetPixel(static_cast<INT>(x), static_cast<INT>(y), &c) != Gdiplus::Ok) {
                    return false;
                }

                const float gray =
                    (0.299f * static_cast<float>(c.GetRed()) +
                     0.587f * static_cast<float>(c.GetGreen()) +
                     0.114f * static_cast<float>(c.GetBlue())) / 255.0f;
                out[y * w + x] = gray;
            }
        }

        return true;
    }
#endif

    static bool read_token(std::ifstream& f, std::string& out)
    {
        out.clear();
        while (f >> out) {
            if (!out.empty() && out[0] == '#') {
                std::string discard;
                std::getline(f, discard);
                continue;
            }
            return true;
        }
        return false;
    }

    static bool read_pnm_grayscale(const std::string& path,
                                   int expected_h,
                                   int expected_w,
                                   std::vector<float>& out)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            return false;
        }

        std::string magic;
        if (!(f >> magic)) {
            return false;
        }

        std::string tok;
        if (!read_token(f, tok)) {
            return false;
        }
        const int w = std::stoi(tok);
        if (!read_token(f, tok)) {
            return false;
        }
        const int h = std::stoi(tok);
        if (!read_token(f, tok)) {
            return false;
        }
        const int maxv = std::stoi(tok);
        if (w != expected_w || h != expected_h || maxv <= 0) {
            return false;
        }

        out.assign(h * w, 0.0f);

        if (magic == "P2") {
            for (int i = 0; i < h * w; ++i) {
                if (!read_token(f, tok)) {
                    return false;
                }
                out[i] = static_cast<float>(std::stoi(tok)) / static_cast<float>(maxv);
            }
            return true;
        }

        if (magic == "P5") {
            f.get();
            std::vector<unsigned char> bytes(static_cast<size_t>(h * w));
            f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!f) {
                return false;
            }
            for (int i = 0; i < h * w; ++i) {
                out[i] = static_cast<float>(bytes[static_cast<size_t>(i)]) / static_cast<float>(maxv);
            }
            return true;
        }

        if (magic == "P3") {
            for (int i = 0; i < h * w; ++i) {
                std::string r, g, b;
                if (!read_token(f, r) || !read_token(f, g) || !read_token(f, b)) {
                    return false;
                }
                const float rf = static_cast<float>(std::stoi(r));
                const float gf = static_cast<float>(std::stoi(g));
                const float bf = static_cast<float>(std::stoi(b));
                out[i] = (0.299f * rf + 0.587f * gf + 0.114f * bf) / static_cast<float>(maxv);
            }
            return true;
        }

        if (magic == "P6") {
            f.get();
            std::vector<unsigned char> bytes(static_cast<size_t>(h * w * 3));
            f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!f) {
                return false;
            }
            for (int i = 0; i < h * w; ++i) {
                const int base = i * 3;
                const float rf = static_cast<float>(bytes[static_cast<size_t>(base + 0)]);
                const float gf = static_cast<float>(bytes[static_cast<size_t>(base + 1)]);
                const float bf = static_cast<float>(bytes[static_cast<size_t>(base + 2)]);
                out[i] = (0.299f * rf + 0.587f * gf + 0.114f * bf) / static_cast<float>(maxv);
            }
            return true;
        }

        return false;
    }

public:
    ImageFolderLoader(std::string root_dir,
                      int image_h,
                      int image_w)
        : root(std::move(root_dir)),
          target_h(image_h),
          target_w(image_w)
    {
    }

    bool load(Dataset& out) const override
    {
        namespace fs = std::filesystem;
        const fs::path root_path(root);
        if (!fs::exists(root_path) || !fs::is_directory(root_path)) {
            return false;
        }

        std::vector<fs::path> class_dirs;
        for (const auto& entry : fs::directory_iterator(root_path)) {
            if (entry.is_directory()) {
                class_dirs.push_back(entry.path());
            }
        }
        std::sort(class_dirs.begin(), class_dirs.end());
        if (class_dirs.empty()) {
            return false;
        }

        std::vector<std::vector<float>> images;
        std::vector<int> labels;
        std::vector<std::string> class_names;

        for (size_t ci = 0; ci < class_dirs.size(); ++ci) {
            class_names.push_back(class_dirs[ci].filename().string());
            for (const auto& file : fs::directory_iterator(class_dirs[ci])) {
                if (!file.is_regular_file() || !is_image_ext(file.path())) {
                    continue;
                }
                std::vector<float> gray;
                const std::string ext = file.path().extension().string();
                std::string e;
                e.reserve(ext.size());
                for (char ch : ext) {
                    e.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
                }

                bool ok = false;
                if (e == ".pgm" || e == ".ppm") {
                    ok = read_pnm_grayscale(file.path().string(), target_h, target_w, gray);
                }
#if defined(_WIN32)
                else if (e == ".png" || e == ".jpg" || e == ".jpeg" || e == ".bmp") {
                    ok = decode_with_gdiplus(file.path().string(), target_h, target_w, gray);
                }
#endif

                if (!ok) {
                    continue;
                }
                images.push_back(std::move(gray));
                labels.push_back(static_cast<int>(ci));
            }
        }

        if (images.empty()) {
            return false;
        }

        const int n = static_cast<int>(images.size());
        const int classes = static_cast<int>(class_dirs.size());

        out.X = Tensor({n, 1, target_h, target_w});
        out.Y = Tensor({n, classes});
        out.class_names = std::move(class_names);

        for (int i = 0; i < n; ++i) {
            for (int p = 0; p < target_h * target_w; ++p) {
                out.X.data[i * target_h * target_w + p] = images[i][p];
            }
            for (int c = 0; c < classes; ++c) {
                out.Y.data[i * classes + c] = 0.0f;
            }
            out.Y.data[i * classes + labels[i]] = 1.0f;
        }

        return true;
    }
};

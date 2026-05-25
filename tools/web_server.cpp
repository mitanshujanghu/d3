#include "tabular_workbench.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "Ws2_32.lib")
using SocketHandle = SOCKET;
static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketHandle = int;
static constexpr SocketHandle kInvalidSocket = -1;
#endif

#ifndef TRAINING_UI_FILE
#define TRAINING_UI_FILE "web/index.html"
#endif

namespace {

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string query;
    std::map<std::string, std::string> headers;
    std::string body;
};

std::string trim(const std::string& value)
{
    std::size_t start = 0;
    while (start < value.size() &&
           std::isspace(static_cast<unsigned char>(value[start]))) {
        ++start;
    }

    std::size_t end = value.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }

    return value.substr(start, end - start);
}

void close_socket(SocketHandle socket_handle)
{
#ifdef _WIN32
    closesocket(socket_handle);
#else
    close(socket_handle);
#endif
}

std::string url_decode(const std::string& text)
{
    std::string out;
    out.reserve(text.size());

    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (ch == '+' ) {
            out.push_back(' ');
            continue;
        }

        if (ch == '%' && i + 2 < text.size()) {
            const std::string hex = text.substr(i + 1, 2);
            char* end = nullptr;
            const long value = std::strtol(hex.c_str(), &end, 16);
            if (end != nullptr && *end == '\0') {
                out.push_back(static_cast<char>(value));
                i += 2;
                continue;
            }
        }

        out.push_back(ch);
    }

    return out;
}

std::map<std::string, std::string> parse_query(const std::string& query)
{
    std::map<std::string, std::string> params;
    std::stringstream stream(query);
    std::string pair;
    while (std::getline(stream, pair, '&')) {
        if (pair.empty()) {
            continue;
        }

        const std::size_t eq = pair.find('=');
        if (eq == std::string::npos) {
            params[url_decode(pair)] = "";
            continue;
        }

        params[url_decode(pair.substr(0, eq))] = url_decode(pair.substr(eq + 1));
    }

    return params;
}

bool is_safe_token(const std::string& value)
{
    if (value.empty()) {
        return false;
    }

    for (char ch : value) {
        const bool ok =
            std::isalnum(static_cast<unsigned char>(ch)) ||
            ch == '.' || ch == '_' || ch == '-';
        if (!ok) {
            return false;
        }
    }

    return true;
}

std::string json_escape(const std::string& value)
{
    std::ostringstream oss;
    for (char ch : value) {
        switch (ch) {
            case '\\':
                oss << "\\\\";
                break;
            case '"':
                oss << "\\\"";
                break;
            case '\n':
                oss << "\\n";
                break;
            case '\r':
                oss << "\\r";
                break;
            case '\t':
                oss << "\\t";
                break;
            default:
                oss << ch;
                break;
        }
    }
    return oss.str();
}

std::string build_run_result_json(const webtrain::RunResult& result)
{
    std::ostringstream out;
    out << "{";
    out << "\"ok\":true,";
    out << "\"run_id\":\"" << json_escape(result.run_id) << "\",";
    out << "\"task\":\"" << json_escape(result.task) << "\",";
    out << "\"metric_name\":\"" << json_escape(result.metric_name) << "\",";
    out << "\"maximize_metric\":" << (result.maximize_metric ? "true" : "false") << ",";
    out << "\"best_model\":\"" << json_escape(result.best_model_name) << "\",";
    out << "\"best_metric\":" << result.best_metric << ",";
    out << "\"dataset\":{";
    out << "\"samples\":" << result.dataset.samples << ",";
    out << "\"features\":" << result.dataset.features << ",";
    out << "\"target_size\":" << result.dataset.target_size << ",";
    out << "\"classification\":" << (result.dataset.classification ? "true" : "false") << ",";
    out << "\"feature_names\":[";
    for (std::size_t i = 0; i < result.dataset.feature_names.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        out << "\"" << json_escape(result.dataset.feature_names[i]) << "\"";
    }
    out << "],";
    out << "\"class_names\":[";
    for (std::size_t i = 0; i < result.dataset.class_names.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        out << "\"" << json_escape(result.dataset.class_names[i]) << "\"";
    }
    out << "]";
    out << "},";
    out << "\"candidates\":[";
    for (std::size_t i = 0; i < result.candidates.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        const webtrain::CandidateSummary& candidate = result.candidates[i];
        out << "{";
        out << "\"name\":\"" << json_escape(candidate.name) << "\",";
        out << "\"train_metric\":" << candidate.train_metric << ",";
        out << "\"validation_metric\":" << candidate.validation_metric;
        out << "}";
    }
    out << "],";
    out << "\"loss_history\":[";
    for (std::size_t i = 0; i < result.loss_history.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        out << result.loss_history[i];
    }
    out << "],";
    out << "\"downloads\":[";
    for (std::size_t i = 0; i < result.downloads.size(); ++i) {
        if (i > 0) {
            out << ",";
        }
        const webtrain::DownloadArtifact& artifact = result.downloads[i];
        out << "{";
        out << "\"label\":\"" << json_escape(artifact.label) << "\",";
        out << "\"path\":\"/artifacts/" << json_escape(result.run_id)
            << "/" << json_escape(artifact.filename) << "\"";
        out << "}";
    }
    out << "]";
    out << "}";
    return out.str();
}

std::string build_error_json(const std::string& message)
{
    return std::string("{\"ok\":false,\"error\":\"") + json_escape(message) + "\"}";
}

std::string read_file_text(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::vector<char> read_file_binary(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    in.seekg(0, std::ios::end);
    const std::streamsize size = in.tellg();
    in.seekg(0, std::ios::beg);

    std::vector<char> bytes(static_cast<std::size_t>(size));
    if (size > 0) {
        in.read(bytes.data(), size);
    }
    return bytes;
}

std::string mime_type_for_path(const std::filesystem::path& path)
{
    const std::string ext = path.extension().string();
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".json") return "application/json; charset=utf-8";
    if (ext == ".csv") return "text/csv; charset=utf-8";
    if (ext == ".dot") return "text/plain; charset=utf-8";
    if (ext == ".js") return "text/javascript; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    return "application/octet-stream";
}

bool send_all(SocketHandle client, const char* data, std::size_t length)
{
    std::size_t sent_total = 0;
    while (sent_total < length) {
#ifdef _WIN32
        const int sent = send(client, data + sent_total, static_cast<int>(length - sent_total), 0);
#else
        const ssize_t sent = send(client, data + sent_total, length - sent_total, 0);
#endif
        if (sent <= 0) {
            return false;
        }
        sent_total += static_cast<std::size_t>(sent);
    }
    return true;
}

void send_response(SocketHandle client,
                   int status_code,
                   const std::string& reason,
                   const std::string& content_type,
                   const std::vector<char>& body,
                   const std::vector<std::string>& extra_headers = {})
{
    std::ostringstream headers;
    headers << "HTTP/1.1 " << status_code << " " << reason << "\r\n";
    headers << "Content-Type: " << content_type << "\r\n";
    headers << "Content-Length: " << body.size() << "\r\n";
    headers << "Connection: close\r\n";
    headers << "Access-Control-Allow-Origin: *\r\n";
    headers << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    headers << "Access-Control-Allow-Headers: Content-Type\r\n";
    for (const std::string& header : extra_headers) {
        headers << header << "\r\n";
    }
    headers << "\r\n";

    const std::string header_text = headers.str();
    send_all(client, header_text.data(), header_text.size());
    if (!body.empty()) {
        send_all(client, body.data(), body.size());
    }
}

void send_text_response(SocketHandle client,
                        int status_code,
                        const std::string& reason,
                        const std::string& content_type,
                        const std::string& body,
                        const std::vector<std::string>& extra_headers = {})
{
    const std::vector<char> bytes(body.begin(), body.end());
    send_response(client, status_code, reason, content_type, bytes, extra_headers);
}

HttpRequest parse_http_request(const std::string& raw)
{
    const std::size_t headers_end = raw.find("\r\n\r\n");
    if (headers_end == std::string::npos) {
        throw std::runtime_error("Incomplete HTTP request.");
    }

    const std::string header_blob = raw.substr(0, headers_end);
    HttpRequest request;

    std::stringstream header_stream(header_blob);
    std::string request_line;
    if (!std::getline(header_stream, request_line)) {
        throw std::runtime_error("Missing request line.");
    }
    if (!request_line.empty() && request_line.back() == '\r') {
        request_line.pop_back();
    }

    std::stringstream request_line_stream(request_line);
    request_line_stream >> request.method >> request.target;
    if (request.method.empty() || request.target.empty()) {
        throw std::runtime_error("Invalid request line.");
    }

    const std::size_t query_pos = request.target.find('?');
    if (query_pos == std::string::npos) {
        request.path = request.target;
        request.query.clear();
    } else {
        request.path = request.target.substr(0, query_pos);
        request.query = request.target.substr(query_pos + 1);
    }

    std::string line;
    while (std::getline(header_stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        request.headers[trim(line.substr(0, colon))] = trim(line.substr(colon + 1));
    }

    request.body = raw.substr(headers_end + 4);
    return request;
}

std::string read_http_message(SocketHandle client)
{
    std::string raw;
    char buffer[8192];
    std::size_t content_length = 0;
    bool header_complete = false;
    std::size_t total_needed = 0;

    while (true) {
#ifdef _WIN32
        const int received = recv(client, buffer, static_cast<int>(sizeof(buffer)), 0);
#else
        const ssize_t received = recv(client, buffer, sizeof(buffer), 0);
#endif
        if (received <= 0) {
            break;
        }

        raw.append(buffer, buffer + received);

        if (!header_complete) {
            const std::size_t header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                header_complete = true;
                const std::string header_blob = raw.substr(0, header_end);
                std::stringstream stream(header_blob);
                std::string line;
                while (std::getline(stream, line)) {
                    if (!line.empty() && line.back() == '\r') {
                        line.pop_back();
                    }
                    const std::size_t colon = line.find(':');
                    if (colon == std::string::npos) {
                        continue;
                    }
                    const std::string key = trim(line.substr(0, colon));
                    const std::string value = trim(line.substr(colon + 1));
                    if (key == "Content-Length") {
                        content_length = static_cast<std::size_t>(std::stoul(value));
                        break;
                    }
                }
                total_needed = header_end + 4 + content_length;
            }
        }

        if (header_complete && raw.size() >= total_needed) {
            break;
        }
    }

    return raw;
}

std::filesystem::path artifact_file_path(const std::string& run_id, const std::string& filename)
{
    if (!is_safe_token(run_id) || !is_safe_token(filename)) {
        throw std::runtime_error("Invalid artifact path.");
    }

    return std::filesystem::current_path() / "web_runs" / run_id / filename;
}

void handle_request(SocketHandle client, const HttpRequest& request)
{
    if (request.method == "OPTIONS") {
        send_text_response(client, 204, "No Content", "text/plain; charset=utf-8", "");
        return;
    }

    if (request.method == "GET" && (request.path == "/" || request.path == "/index.html")) {
        const std::string html = read_file_text(TRAINING_UI_FILE);
        send_text_response(client, 200, "OK", "text/html; charset=utf-8", html);
        return;
    }

    if (request.method == "GET" && request.path == "/api/health") {
        send_text_response(client, 200, "OK", "application/json; charset=utf-8",
                           "{\"ok\":true,\"status\":\"ready\"}");
        return;
    }

    if (request.method == "POST" && request.path == "/api/train") {
        const std::map<std::string, std::string> query = parse_query(request.query);
        const bool has_header =
            query.find("header") == query.end() ||
            (query.at("header") != "0" && query.at("header") != "false");
        const std::string filename =
            query.find("filename") == query.end() ? "dataset.csv" : query.at("filename");
        int epochs = 30;
        if (query.find("epochs") != query.end()) {
            epochs = std::max(1, std::stoi(query.at("epochs")));
        }

        try {
            const webtrain::RunResult result = webtrain::run_training_workbench(
                request.body,
                filename,
                has_header,
                epochs);
            send_text_response(client,
                               200,
                               "OK",
                               "application/json; charset=utf-8",
                               build_run_result_json(result));
        } catch (const std::exception& ex) {
            send_text_response(client,
                               400,
                               "Bad Request",
                               "application/json; charset=utf-8",
                               build_error_json(ex.what()));
        }
        return;
    }

    if (request.method == "GET" && request.path.rfind("/artifacts/", 0) == 0) {
        const std::string remainder = request.path.substr(std::string("/artifacts/").size());
        const std::size_t slash = remainder.find('/');
        if (slash == std::string::npos) {
            send_text_response(client, 404, "Not Found", "application/json; charset=utf-8",
                               build_error_json("Artifact not found."));
            return;
        }

        const std::string run_id = remainder.substr(0, slash);
        const std::string filename = remainder.substr(slash + 1);

        try {
            const std::filesystem::path file_path = artifact_file_path(run_id, filename);
            if (!std::filesystem::exists(file_path)) {
                send_text_response(client, 404, "Not Found", "application/json; charset=utf-8",
                                   build_error_json("Artifact not found."));
                return;
            }

            const std::vector<char> bytes = read_file_binary(file_path);
            send_response(client,
                          200,
                          "OK",
                          mime_type_for_path(file_path),
                          bytes,
                          {"Content-Disposition: attachment; filename=\"" + filename + "\""});
        } catch (const std::exception& ex) {
            send_text_response(client,
                               400,
                               "Bad Request",
                               "application/json; charset=utf-8",
                               build_error_json(ex.what()));
        }
        return;
    }

    send_text_response(client,
                       404,
                       "Not Found",
                       "application/json; charset=utf-8",
                       build_error_json("Route not found."));
}

SocketHandle create_server_socket(int port)
{
    const SocketHandle server = socket(AF_INET, SOCK_STREAM, 0);
    if (server == kInvalidSocket) {
        throw std::runtime_error("Failed to create socket.");
    }

    int reuse = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR,
#ifdef _WIN32
               reinterpret_cast<const char*>(&reuse),
#else
               &reuse,
#endif
               sizeof(reuse));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(static_cast<std::uint16_t>(port));

    if (bind(server, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        close_socket(server);
        throw std::runtime_error("Failed to bind socket to port " + std::to_string(port) + ".");
    }

    if (listen(server, 16) < 0) {
        close_socket(server);
        throw std::runtime_error("Failed to listen on socket.");
    }

    return server;
}

} // namespace

int main(int argc, char** argv)
{
#ifdef _WIN32
    WSADATA wsa_data{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa_data) != 0) {
        std::cerr << "Failed to initialize WinSock.\n";
        return 1;
    }
#endif

    int port = 8080;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) {
            port = std::stoi(argv[++i]);
        }
    }

    try {
        std::filesystem::create_directories(std::filesystem::current_path() / "web_runs");
        SocketHandle server = create_server_socket(port);

        std::cout << "Training web app running on http://127.0.0.1:" << port << "\n";
        std::cout << "Artifacts will be saved under "
                  << (std::filesystem::current_path() / "web_runs").string()
                  << "\n";

        while (true) {
            sockaddr_in client_addr{};
#ifdef _WIN32
            int client_len = sizeof(client_addr);
#else
            socklen_t client_len = sizeof(client_addr);
#endif
            const SocketHandle client = accept(
                server,
                reinterpret_cast<sockaddr*>(&client_addr),
                &client_len);

            if (client == kInvalidSocket) {
                continue;
            }

            try {
                const std::string raw_request = read_http_message(client);
                if (!raw_request.empty()) {
                    const HttpRequest request = parse_http_request(raw_request);
                    handle_request(client, request);
                }
            } catch (const std::exception& ex) {
                send_text_response(client,
                                   500,
                                   "Internal Server Error",
                                   "application/json; charset=utf-8",
                                   build_error_json(ex.what()));
            }

            close_socket(client);
        }
    } catch (const std::exception& ex) {
        std::cerr << "web app failed: " << ex.what() << "\n";
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

# syntax=docker/dockerfile:1

# Stage 1: build the React SPA into internal/webui/dist
FROM node:20-alpine AS web
WORKDIR /src
COPY web/package.json web/package-lock.json ./web/
RUN npm --prefix web ci
COPY web ./web
RUN npm --prefix web run build

# Stage 2: build the Go binary (embeds the built SPA)
FROM golang:1.25-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
COPY --from=web /src/internal/webui/dist ./internal/webui/dist
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/fit ./cmd/fit

# Stage 3: runtime
FROM gcr.io/distroless/static
COPY --from=build /out/fit /fit
EXPOSE 8080
ENTRYPOINT ["/fit"]

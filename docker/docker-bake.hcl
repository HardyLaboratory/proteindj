variable "REGISTRY" {
  default = "docker.io/hardylaboratory"
}

variable "VERSION" {
  default = "v3.1"
}

# One ROCm 6.x (jax 0.4.x wheels) and one ROCm 7.x release across all images.
variable "ROCM6_VERSION" {
  default = "6.2.4"
}

variable "ROCM7_VERSION" {
  default = "7.0.2"
}

variable "TORCH_ROCM6_INDEX" {
  default = "rocm6.2.4"
}

variable "TORCH_ROCM7_INDEX" {
  default = "rocm7.2"
}

variable "SOURCE_URL" {
  default = "https://github.com/hardylaboratory/proteindj"
}

group "default" {
  targets = [
    "python_tools",
    "bindcraft-cuda", "bindcraft-rocm",
    "boltz2-cuda", "boltz2-rocm",
    "boltzgen-cuda", "boltzgen-rocm",
    "dl_binder_design-cuda", "dl_binder_design-rocm",
    "fampnn-cuda", "fampnn-rocm",
    "rfd4-cuda", "rfd4-rocm",
    "rfdiffusion-cuda", "rfdiffusion-rocm",
    "partialcraft-cuda", "partialcraft-rocm",
  ]
}

# CPU-only, so it has no backend suffix.
target "python_tools" {
  dockerfile = "Dockerfile.python_tools.dockerfile"
  tags       = ["${REGISTRY}/proteindj-python_tools:${VERSION}"]
  platforms  = ["linux/amd64"]
  labels = {
    "org.opencontainers.image.source"  = SOURCE_URL
    "org.opencontainers.image.version" = VERSION
  }
}

target "gpu" {
  name = "${tool}-${backend}"
  matrix = {
    tool    = ["bindcraft", "boltz2", "boltzgen", "dl_binder_design", "fampnn", "rfd4", "rfdiffusion"]
    backend = ["cuda", "rocm"]
  }
  dockerfile = "Dockerfile.${tool}.dockerfile"
  args = {
    GPU_BACKEND      = backend
    ROCM_VERSION     = tool == "dl_binder_design" ? ROCM6_VERSION : ROCM7_VERSION
    TORCH_ROCM_INDEX = tool == "dl_binder_design" ? TORCH_ROCM6_INDEX : TORCH_ROCM7_INDEX
  }
  tags      = ["${REGISTRY}/proteindj-${tool}:${VERSION}-${backend}"]
  platforms = ["linux/amd64"]
  labels = {
    "org.opencontainers.image.source"  = SOURCE_URL
    "org.opencontainers.image.version" = VERSION
  }
}

# PartialCraft and nudgeMPNN are private, so this image alone needs a token to build. It gets
# a target of its own to keep that secret off every other build, which would otherwise fail
# whenever the token is absent. `tool` stays a list because scripts/pull_containers.sh reads
# the tool names out of this file and would not see a target without one.
target "partialcraft" {
  name = "${tool}-${backend}"
  matrix = {
    tool    = ["partialcraft"]
    backend = ["cuda", "rocm"]
  }
  dockerfile = "Dockerfile.${tool}.dockerfile"
  args = {
    GPU_BACKEND  = backend
    ROCM_VERSION = ROCM7_VERSION
  }
  secret    = ["type=env,id=gh_token,env=PARTIALCRAFT_TOKEN"]
  tags      = ["${REGISTRY}/proteindj-${tool}:${VERSION}-${backend}"]
  platforms = ["linux/amd64"]
  labels = {
    "org.opencontainers.image.source"  = SOURCE_URL
    "org.opencontainers.image.version" = VERSION
  }
}

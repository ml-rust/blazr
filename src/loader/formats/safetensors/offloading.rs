//! GPU+CPU offloading for SafeTensors loading

#[cfg(feature = "cuda")]
use std::path::Path;

#[cfg(feature = "cuda")]
use anyhow::{anyhow, Result};

#[cfg(feature = "cuda")]
use boostr::format::{DevicePlacement, LayerDeviceMap, SafeTensorsLoader};
#[cfg(feature = "cuda")]
use boostr::model::LoadedModel;
#[cfg(feature = "cuda")]
use boostr::ops::TensorOps;
#[cfg(feature = "cuda")]
use boostr::VarBuilder;
#[cfg(feature = "cuda")]
use boostr::VarMap;
#[cfg(feature = "cuda")]
use boostr::{DType, Runtime};

#[cfg(feature = "cuda")]
use crate::config::{BlazrConfig, DtypeRequest};

#[cfg(feature = "cuda")]
use super::config::checkpoint_compute_dtype;
#[cfg(feature = "cuda")]
use super::detect_arch::{detect_awq, detect_gptq};
#[cfg(feature = "cuda")]
use super::regular::{config_dir_of, resolve_config};
#[cfg(feature = "cuda")]
use super::tensors::TensorPolicy;

/// VRAM reserved for KV cache and working memory (2GB default)
const DEFAULT_KV_CACHE_RESERVE: u64 = 2 * 1024 * 1024 * 1024;

/// Load options for GPU+CPU offloading
#[derive(Debug, Clone)]
pub struct OffloadingOptions {
    /// Available VRAM in bytes (auto-detect if None)
    pub vram_limit: Option<u64>,
    /// Reserve this much VRAM for KV cache and working memory
    pub kv_cache_reserve: u64,
    /// Force specific number of layers on GPU (auto-calculate if None)
    pub gpu_layers: Option<usize>,
}

impl Default for OffloadingOptions {
    fn default() -> Self {
        Self {
            vram_limit: None,
            kv_cache_reserve: DEFAULT_KV_CACHE_RESERVE,
            gpu_layers: None,
        }
    }
}

impl OffloadingOptions {
    /// Create with specific VRAM limit
    pub fn with_vram_limit(vram_bytes: u64) -> Self {
        Self {
            vram_limit: Some(vram_bytes),
            ..Default::default()
        }
    }

    /// Set number of layers to keep on GPU
    pub fn gpu_layers(mut self, layers: usize) -> Self {
        self.gpu_layers = Some(layers);
        self
    }
}

/// Information about layer offloading. The default, all zero, describes a
/// load that placed no layers.
#[derive(Debug, Clone, Default)]
pub struct OffloadingInfo {
    /// Number of layers on GPU
    pub gpu_layers: usize,
    /// Number of layers on CPU
    pub cpu_layers: usize,
    /// Total bytes on GPU
    pub gpu_bytes: u64,
    /// Total bytes on CPU
    pub cpu_bytes: u64,
    /// Total number of layers
    pub total_layers: usize,
}

#[cfg(feature = "cuda")]
pub fn load_safetensors_with_offloading<R: Runtime<DType = DType>, P: AsRef<Path>>(
    path: P,
    gpu_device: &R::Device,
    options: OffloadingOptions,
    request: Option<&DtypeRequest>,
) -> Result<(LoadedModel<R>, BlazrConfig, OffloadingInfo)>
where
    R::Client: TensorOps<R> + boostr::quant::DequantOps<R> + boostr::quant::QuantMatmulOps<R>,
{
    use boostr::{CpuDevice, CpuRuntime};

    let path = path.as_ref();

    let config_dir = config_dir_of(path);

    let mut loader =
        SafeTensorsLoader::open(path).map_err(|e| anyhow!("Failed to open SafeTensors: {}", e))?;

    // Check if this is a GPTQ model — delegate to GPTQ loader
    if detect_gptq(&loader, config_dir) {
        let (model, config) = super::gptq::load_safetensors_gptq(path, gpu_device, request)?;
        return Ok((model, config, OffloadingInfo::default()));
    }

    // Check if this is an AWQ model — delegate to AWQ loader which handles
    // qweight/qzeros/scales triplets and DecomposedQuantTensor construction
    if detect_awq(&loader, config_dir) {
        let (model, config) = super::awq::load_safetensors_awq(path, gpu_device, request)?;
        return Ok((model, config, OffloadingInfo::default()));
    }

    // Resolve the compute dtype before any weight loads. Tensor names are
    // read only when no config.json describes the model.
    let compute = checkpoint_compute_dtype::<R>(config_dir, request);
    let config = resolve_config(&loader, config_dir, compute)?;
    let total_layers = config.model.num_layers;
    let policy = TensorPolicy::new(&config.model, compute);
    let client = R::default_client(gpu_device);

    // Tensors the model never reads stay on disk and out of the budget.
    let tensor_names: Vec<String> = loader
        .tensor_names()
        .into_iter()
        .filter(|name| policy.reads(name))
        .collect();
    let mut model_bytes = 0u64;
    for name in &tensor_names {
        let info = loader
            .tensor_info(name)
            .map_err(|e| anyhow!("Failed to get tensor info for '{}': {}", name, e))?;
        model_bytes += info.size_bytes() as u64;
    }

    let vram_limit = options
        .vram_limit
        .unwrap_or_else(|| get_available_vram::<R>(gpu_device).unwrap_or(10 * 1024 * 1024 * 1024));

    let gpu_layers = options.gpu_layers.unwrap_or_else(|| {
        let usable_vram = vram_limit.saturating_sub(options.kv_cache_reserve);
        let bytes_per_layer = if total_layers > 0 {
            model_bytes / total_layers as u64
        } else {
            model_bytes
        };
        match usable_vram.checked_div(bytes_per_layer) {
            Some(fits) => (fits as usize).min(total_layers),
            None => total_layers,
        }
    });

    let device_map = LayerDeviceMap::with_gpu_layers(total_layers, gpu_layers);
    let layer_prefix = layer_prefix(&tensor_names);

    let model_gb = model_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_gb = vram_limit as f64 / (1024.0 * 1024.0 * 1024.0);

    if model_bytes > vram_limit {
        return Err(anyhow!(
            "Model ({:.2} GB) exceeds available GPU memory ({:.2} GB).\n\n\
            CPU staging can reduce peak memory during loading, but the model\n\
            still needs to fit entirely on GPU for inference.\n\n\
            Options:\n\
            1. Use a quantized version (GGUF Q4_K_M) which uses ~3-4x less memory\n\
            2. Use a smaller model (e.g., Mistral-7B needs ~14GB, try 3B models)\n\
            3. Use a GPU with more VRAM\n\
            4. Wait for true layer-by-layer CPU offloading in a future version",
            model_gb,
            vram_gb
        ));
    }

    tracing::info!(
        "Loading model with {} layers direct to GPU, {} via CPU staging (VRAM: {:.2} GB, model: {:.2} GB)",
        gpu_layers,
        total_layers.saturating_sub(gpu_layers),
        vram_gb,
        model_gb
    );

    let mut var_map = VarMap::<R>::new();
    let cpu_dev = CpuDevice::new();

    let mut gpu_direct_count = 0;
    let mut cpu_staged_count = 0;
    let mut gpu_bytes = 0u64;
    let mut staged_bytes = 0u64;

    let mut primary_tensors = Vec::new();
    let mut secondary_tensors = Vec::new();

    for name in tensor_names {
        let layer_idx = extract_layer_index(&name, layer_prefix);
        let placement = match layer_idx {
            Some(idx) => device_map.placement(idx),
            None => DevicePlacement::Gpu,
        };
        match placement {
            DevicePlacement::Gpu => primary_tensors.push(name),
            DevicePlacement::Cpu => secondary_tensors.push(name),
        }
    }

    tracing::info!(
        "Loading {} tensors directly to GPU...",
        primary_tensors.len()
    );
    for (idx, name) in primary_tensors.iter().enumerate() {
        if idx % 50 == 0 {
            tracing::debug!(
                "Loading GPU tensor {}/{}: {}",
                idx + 1,
                primary_tensors.len(),
                name
            );
        }

        let info = loader
            .tensor_info(name)
            .map_err(|e| anyhow!("Failed to get tensor info for '{}': {}", name, e))?;
        let tensor_bytes = info.size_bytes() as u64;

        let tensor = loader
            .load_tensor::<R>(name, gpu_device)
            .map_err(|e| anyhow!("Failed to load tensor '{}' to GPU: {}", name, e))?;
        let tensor = policy
            .admit(&client, tensor)
            .map_err(|e| anyhow!("tensor '{name}' did not cast: {e}"))?;
        var_map.insert(name.clone(), tensor);
        gpu_direct_count += 1;
        gpu_bytes += tensor_bytes;
    }

    if !secondary_tensors.is_empty() {
        tracing::info!(
            "Staging {} tensors via CPU (this may take a while)...",
            secondary_tensors.len()
        );

        for (idx, name) in secondary_tensors.iter().enumerate() {
            if idx % 20 == 0 {
                tracing::debug!(
                    "Staging tensor {}/{}: {}",
                    idx + 1,
                    secondary_tensors.len(),
                    name
                );
            }

            let info = loader
                .tensor_info(name)
                .map_err(|e| anyhow!("Failed to get tensor info for '{}': {}", name, e))?;
            let tensor_bytes = info.size_bytes() as u64;

            let cpu_tensor = loader
                .load_tensor::<CpuRuntime>(name, &cpu_dev)
                .map_err(|e| anyhow!("Failed to load tensor '{}' to CPU: {}", name, e))?;

            let bytes = cpu_tensor
                .to_bytes()
                .map_err(|e| anyhow!("Failed to get bytes from CPU tensor '{}': {}", name, e))?;
            let shape = cpu_tensor.shape().to_vec();
            let dtype = cpu_tensor.dtype();

            let gpu_tensor =
                create_gpu_tensor_from_bytes::<R>(&bytes, &shape, dtype, gpu_device)
                    .map_err(|e| anyhow!("Failed to transfer tensor '{}' to GPU: {}", name, e))?;

            drop(cpu_tensor);
            let gpu_tensor = policy
                .admit(&client, gpu_tensor)
                .map_err(|e| anyhow!("tensor '{name}' did not cast: {e}"))?;

            var_map.insert(name.clone(), gpu_tensor);
            cpu_staged_count += 1;
            staged_bytes += tensor_bytes;
        }
    }

    tracing::info!(
        "Loaded {} tensors: {} direct ({:.2} GB), {} staged ({:.2} GB)",
        gpu_direct_count + cpu_staged_count,
        gpu_direct_count,
        gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        cpu_staged_count,
        staged_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    // Put a non-Llama checkpoint into the layout its model reads.
    policy.finish(&mut var_map, &config.model, gpu_device)?;
    let mut vb = VarBuilder::new(&mut var_map, gpu_device);

    let model = LoadedModel::load(&config.model, &mut vb)
        .map_err(|e| anyhow!("Failed to load model: {}", e))?;

    let offloading_info = OffloadingInfo {
        gpu_layers,
        cpu_layers: total_layers.saturating_sub(gpu_layers),
        gpu_bytes: gpu_bytes + staged_bytes,
        cpu_bytes: 0,
        total_layers,
    };

    Ok((model, config, offloading_info))
}

#[cfg(feature = "cuda")]
fn create_gpu_tensor_from_bytes<R: Runtime<DType = DType>>(
    bytes: &[u8],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<boostr::tensor::Tensor<R>>
where
    R::Client: TensorOps<R> + boostr::quant::DequantOps<R>,
{
    use boostr::tensor::Tensor;

    match dtype {
        DType::F32 => {
            let data: &[f32] = bytemuck::cast_slice(bytes);
            Ok(Tensor::from_slice(data, shape, device)?)
        }
        DType::BF16 => {
            let data: &[half::bf16] = bytemuck::cast_slice(bytes);
            Ok(Tensor::from_slice(data, shape, device)?)
        }
        DType::F16 => {
            let data: &[half::f16] = bytemuck::cast_slice(bytes);
            Ok(Tensor::from_slice(data, shape, device)?)
        }
        _ => Err(anyhow!("Unsupported dtype for GPU transfer: {:?}", dtype)),
    }
}

#[cfg(feature = "cuda")]
fn get_available_vram<R: Runtime>(device: &R::Device) -> Option<u64> {
    use boostr::{CudaDevice, CudaRuntime};

    if R::name() == CudaRuntime::name() {
        use boostr::runtime::Device;

        let device_id = device.id();
        let cuda_device = CudaDevice::new(device_id);
        match cuda_device.memory_info() {
            Ok((free, _total)) => {
                tracing::debug!(
                    "Detected GPU memory: {:.2} GB free",
                    free as f64 / (1024.0 * 1024.0 * 1024.0)
                );
                Some(free)
            }
            Err(e) => {
                tracing::warn!("Failed to query GPU memory: {}", e);
                None
            }
        }
    } else {
        None
    }
}

#[cfg(feature = "cuda")]
fn extract_layer_index(tensor_name: &str, layer_prefix: &str) -> Option<usize> {
    let rest = tensor_name.strip_prefix(layer_prefix)?;
    let dot_pos = rest.find('.')?;
    let index_str = &rest[..dot_pos];
    index_str.parse::<usize>().ok()
}

/// The name prefix of the checkpoint's numbered layers: Qwen3.5's
/// `model.language_model.layers.`, the Hugging Face `model.layers.`, or
/// oxidizr's `layers.`.
#[cfg(feature = "cuda")]
fn layer_prefix(names: &[String]) -> &'static str {
    ["model.language_model.layers.", "model.layers.", "layers."]
        .into_iter()
        .find(|prefix| names.iter().any(|name| name.starts_with(prefix)))
        .unwrap_or("model.layers.")
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use boostr::{CudaDevice, CudaRuntime};

    #[test]
    fn the_budget_comes_from_the_cuda_device() {
        if !boostr::runtime::cuda::is_cuda_available() {
            return;
        }
        let device = CudaDevice::new(0);
        let total = device.total_memory().expect("total memory");
        let free = get_available_vram::<CudaRuntime>(&device).expect("free memory");
        assert!(free > 0 && free <= total, "{free} of {total}");
    }
}

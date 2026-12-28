#include "render.hpp"
#include <iostream>
#include <stdio.h>

__constant__ int height;
__constant__ int width;
__constant__ int num_primitives;
__constant__ float cx, cy, fx, fy;
__constant__ glm::mat3 rotation;
__constant__ glm::vec3 translation;
__constant__ int render_primitives;
#define MIN(a,b) (((a)<(b))?(a):(b))
#define MAX(a,b) (((a)>(b))?(a):(b))

__host__ __device__ static
double calculateSignedArea2(const glm::dvec3& a, const glm::dvec3& b, const glm::dvec3& c) {
	return ((c.x - a.x) * (b.y - a.y) - (b.x - a.x) * (c.y - a.y));
}

__host__ __device__ static
glm::dvec3 calculateBarycentricCoordinate(const glm::dvec3& a, const glm::dvec3& b, const glm::dvec3& c, const glm::dvec3& p) {
	double beta_tri = calculateSignedArea2(a, p, c);
	double gamma_tri = calculateSignedArea2(a, b, p);
	double tri_inv = 1.0f / calculateSignedArea2(a, b, c);
	double beta = beta_tri * tri_inv;
	double gamma = gamma_tri * tri_inv;
	double alpha = 1.0 - beta - gamma;
	return glm::vec3(alpha, beta, gamma);
}

__host__ __device__ static
bool isBarycentricCoordInBounds(const glm::dvec3 barycentricCoord) {
    return barycentricCoord.x >= 0.0 && barycentricCoord.x <= 1.0 &&
           barycentricCoord.y >= 0.0 && barycentricCoord.y <= 1.0 &&
           barycentricCoord.z >= 0.0 && barycentricCoord.z <= 1.0;
}

__host__ __device__ static
double getZAtCoordinate(const glm::dvec3 barycentricCoord, const glm::dvec3& a, const glm::dvec3& b, const glm::dvec3& c) {
	return (barycentricCoord.x * a.z
		+ barycentricCoord.y * b.z
		+ barycentricCoord.z * c.z);
}

__device__ int CompactRGBToInt(const glm::vec3& rgb) {
	return ((int)(rgb.x * 255) << 16)
	+ ((int)(rgb.y * 255) << 8)
	+ ((int)(rgb.z * 255))
	+ (255 << 24);
}

// z-buffer 的 64-bit 打包：高 32 位放線性深度的 float 位元，低 32 位放 payload。
// 深度 > 0 時，float 位元當成無號整數比較的大小順序和 float 本身相同，
// 所以對打包值做 atomicMin，就會一次同時留下「最近的面」和它的 payload，
// 不會出現深度與 payload 分開寫入時的搶寫問題。深度相同時 payload 較小者勝。
__device__ __forceinline__
unsigned long long PackDepth(float depth, int payload) {
	return ((unsigned long long)__float_as_uint(depth) << 32) | (unsigned int)payload;
}

__device__ __forceinline__
float UnpackDepth(unsigned long long z) {
	return __uint_as_float((unsigned int)(z >> 32));
}

__device__ __forceinline__
int UnpackPayload(unsigned long long z) {
	return (int)(unsigned int)(z & 0xFFFFFFFFull);
}

__global__ void NaiveRender_gpu(int* color) {
	int pixel = blockIdx.x * blockDim.x + threadIdx.x;
	if (pixel >= height * width)
		return;
	int y = pixel / width;
	int x = pixel - width * y;

	color[pixel] = CompactRGBToInt(glm::vec3(y / (float)height, x / (float)width, 1));
}

__global__ void Render_gpu(glm::vec3* positions, glm::ivec3* indices, unsigned long long* zbuffer) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= num_primitives)
		return;

	glm::ivec3 face = indices[idx];
	// transform to camera space
	glm::dvec3 p1 = glm::dvec3(rotation * positions[face[0]] + translation);
	glm::dvec3 p2 = glm::dvec3(rotation * positions[face[1]] + translation);
	glm::dvec3 p3 = glm::dvec3(rotation * positions[face[2]] + translation);

	glm::dvec3 n = glm::cross(p2 - p1, p3 - p1);
	// 背面剔除：透視投影下要看法向量和「相機到面的視線」的夾角，dot(n, p1) > 0 才是背面。
	// （原本用 n.z > 0 是正交投影的判斷，對接近平行光軸、位在畫面邊緣的面會誤判，
	//   把朝向相機的牆面剔除，渲染結果出現破洞）
	if (p1.z < 0.02 || p2.z < 0.02 || p3.z < 0.02 || glm::dot(n, p1) > 0)
		return;

	p1.z = 1.0f / p1.z;
	p2.z = 1.0f / p2.z;
	p3.z = 1.0f / p3.z;

	p1.x = p1.x * p1.z;
	p1.y = p1.y * p1.z;
	p2.x = p2.x * p2.z;
	p2.y = p2.y * p2.z;
	p3.x = p3.x * p3.z;
	p3.y = p3.y * p3.z;

	int minX = (MIN(p1.x, MIN(p2.x, p3.x)) * fx + cx);
	int minY = (MIN(p1.y, MIN(p2.y, p3.y)) * fy + cy);
	int maxX = (MAX(p1.x, MAX(p2.x, p3.x)) * fx + cx) + 0.999999f;
	int maxY = (MAX(p1.y, MAX(p2.y, p3.y)) * fy + cy) + 0.999999f;

	minX = MAX(0, minX);
	minY = MAX(0, minY);
	maxX = MIN(width, maxX);
	maxY = MIN(height, maxY);

	for (int py = minY; py <= maxY; ++py) {
		for (int px = minX; px <= maxX; ++px) {
			if (px < 0 || px >= width || py < 0 || py >= height)
				continue;

			float x = (px - cx) / fx;
			float y = (py - cy) / fy;

			glm::dvec3 baryCentricCoordinate = calculateBarycentricCoordinate(p1, p2, p3, glm::dvec3(x, y, 0));
			if (isBarycentricCoordInBounds(baryCentricCoordinate)) {
				int pixel = py * width + px;

				// 在螢幕空間內插 1/z（透視正確），再取倒數得到線性深度
				double inv_z = getZAtCoordinate(baryCentricCoordinate, p1, p2, p3);
				float depth = (float)(1.0 / inv_z);
				if (!(depth > 0.0f))   // 也排除 NaN，確保位元比較的順序正確
					continue;

				// render_primitives == 0：payload 是重心座標打包成的 RGB（除錯用）
				// render_primitives == 1：payload 是三角形編號
				int payload = (render_primitives == 0)
					? CompactRGBToInt(glm::vec3(baryCentricCoordinate))
					: idx;
				atomicMin(&zbuffer[pixel], PackDepth(depth, payload));
			}
		}
	}
}

// Render_gpu 結束後，把 z-buffer 的 payload 拆出來寫到 color 或 findices
// （沒有面的像素維持 ClearBuffer 的初始值：color = 0、findices = -1）
__global__ void ResolvePayload_gpu(unsigned long long* zbuffer, int* color, int* findices) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= height * width)
		return;
	unsigned long long z = zbuffer[idx];
	if (z == Z_EMPTY)
		return;
	if (render_primitives == 0)
		color[idx] = UnpackPayload(z);
	else
		findices[idx] = UnpackPayload(z);
}

__global__ void FetchDepth_gpu(unsigned long long* z, float* depth) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= height * width)
		return;
	unsigned long long z_value = z[idx];
	depth[idx] = (z_value == Z_EMPTY) ? 0.0f : UnpackDepth(z_value);
}

__global__ void FetchVMap_gpu(unsigned long long* d_z, int* findices, glm::vec3* positions, glm::ivec3* faces, glm::ivec3* vindices, glm::vec3* vweights) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= height * width)
		return;
	// findices < 0：沒有面，或 render_primitives == 0 時沒有寫入面編號
	if (d_z[idx] == Z_EMPTY || findices[idx] < 0) {
		vindices[idx] = glm::ivec3(0, 0, 0);
		vweights[idx] = glm::vec3(0, 0, 0);
		return;	
	}
	int px = idx % width;
	int py = idx / width;

	glm::ivec3 face = faces[findices[idx]];
	vindices[idx] = face;
	glm::dvec3 p1 = glm::dvec3(rotation * positions[face[0]] + translation);
	glm::dvec3 p2 = glm::dvec3(rotation * positions[face[1]] + translation);
	glm::dvec3 p3 = glm::dvec3(rotation * positions[face[2]] + translation);

	if (p1.z < 0.2 || p2.z < 0.2 || p3.z < 0.2) {
		vindices[idx] = glm::ivec3(0, 0, 0);
		vweights[idx] = glm::vec3(0, 0, 0);
		return;
	}

	p1.z = 1.0f / p1.z;
	p2.z = 1.0f / p2.z;
	p3.z = 1.0f / p3.z;

	p1.x = p1.x * p1.z;
	p1.y = p1.y * p1.z;
	p2.x = p2.x * p2.z;
	p2.y = p2.y * p2.z;
	p3.x = p3.x * p3.z;
	p3.y = p3.y * p3.z;


	glm::dvec3 barycentric = calculateBarycentricCoordinate(p1, p2, p3, glm::dvec3((px - cx) / fx, (py - cy) / fy, 0));
	double inv_z = 1.0f / getZAtCoordinate(barycentric, p1, p2, p3);
	/*
	if (px == 128 && py == 128) {
		printf("========================\n");
		printf("%f %f %f; %f %f %f; %f %f %f\n", p1.x, p1.y, p1.z, p2.x, p2.y, p2.z, p3.x, p3.y, p3.z);
		printf("%f %f %f %f %f\n", (px - cx) / fx, (py - cy) / fy, barycentric.x,barycentric.y,barycentric.z);
		printf("%f %f %f", barycentric.x * p1.z * inv_z, barycentric.y * p2.z * inv_z, barycentric.z * p3.z * inv_z);
		printf("%f %f %f %f\n", p1.z, p2.z, p3.z, inv_z);
		printf("========================\n");
	}
	if (!(inv_z < 1e6)) {
		printf("Warning!\n");
	}
	*/
	vweights[idx] = glm::vec3(barycentric.x * p1.z * inv_z, barycentric.y * p2.z * inv_z, barycentric.z * p3.z * inv_z);
}

void NaiveRender(FrameBuffer& frameBuffer) {
	int num_pixels = frameBuffer.row * frameBuffer.col;
	cudaMemcpyToSymbol(height, &frameBuffer.row, sizeof(int), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(width, &frameBuffer.col, sizeof(int), 0, cudaMemcpyHostToDevice);

	NaiveRender_gpu<<<(num_pixels + 255) / 256, 256>>>(frameBuffer.d_colors);
}

void Render(VertexBuffer& vertexBuffer, FrameBuffer& frameBuffer, int renderPrimitive) {
	cudaMemcpyToSymbol(height, &frameBuffer.row, sizeof(int), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(width, &frameBuffer.col, sizeof(int), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(cx, &frameBuffer.cx, sizeof(float), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(cy, &frameBuffer.cy, sizeof(float), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(fx, &frameBuffer.fx, sizeof(float), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(fy, &frameBuffer.fy, sizeof(float), 0, cudaMemcpyHostToDevice);

	cudaMemcpyToSymbol(render_primitives, &renderPrimitive, sizeof(int), 0, cudaMemcpyHostToDevice);

	cudaMemcpyToSymbol(rotation, &vertexBuffer.rotation, sizeof(float) * 9, 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(translation, &vertexBuffer.translation, sizeof(float) * 3, 0, cudaMemcpyHostToDevice);

	cudaMemcpyToSymbol(num_primitives, &vertexBuffer.num_indices, sizeof(int), 0, cudaMemcpyHostToDevice);

	Render_gpu<<<(vertexBuffer.num_indices + 255) / 256, 256>>>(vertexBuffer.d_positions, vertexBuffer.d_indices, frameBuffer.d_z);

	int num_pixels = frameBuffer.row * frameBuffer.col;
	ResolvePayload_gpu<<<(num_pixels + 255) / 256, 256>>>(frameBuffer.d_z, frameBuffer.d_colors, frameBuffer.d_findices);
}

void FetchDepth(FrameBuffer& frameBuffer) {
	int num_pixels = frameBuffer.row * frameBuffer.col;
	cudaMemcpyToSymbol(height, &frameBuffer.row, sizeof(int), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(width, &frameBuffer.col, sizeof(int), 0, cudaMemcpyHostToDevice);
	FetchDepth_gpu<<<(num_pixels+255)/256, 256>>>(frameBuffer.d_z, frameBuffer.d_depth);	
}

void FetchVMap(VertexBuffer& vertexBuffer, FrameBuffer& frameBuffer) {
	int num_pixels = frameBuffer.row * frameBuffer.col;
	cudaMemcpyToSymbol(height, &frameBuffer.row, sizeof(int), 0, cudaMemcpyHostToDevice);
	cudaMemcpyToSymbol(width, &frameBuffer.col, sizeof(int), 0, cudaMemcpyHostToDevice);
	FetchVMap_gpu<<<(num_pixels+255)/256, 256>>>(frameBuffer.d_z, frameBuffer.d_findices, vertexBuffer.d_positions, vertexBuffer.d_indices, frameBuffer.d_vindices, frameBuffer.d_vweights);
}

__global__ void Rotate_gpu(glm::vec3* output, glm::vec3* input, glm::mat3 rot, int count) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= count)
		return;
	output[idx] = rot * input[idx];
}

void rotate_cuda(glm::vec3* output, glm::vec3* input, glm::mat3 rot, int count) {
	Rotate_gpu<<<(count + 255) / 256, 256>>>(output, input, rot, count);
}
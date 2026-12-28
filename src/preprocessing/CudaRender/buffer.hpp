#ifndef BUFFER_H_
#define BUFFER_H_

#include <cuda_runtime.h>
#include <glm/glm.hpp>
//#include <opencv2/opencv.hpp>
#include <vector>

// z-buffer 的空值：全部位元為 1，比任何有效的「深度 + payload」都大
#define Z_EMPTY 0xFFFFFFFFFFFFFFFFull

class VertexBuffer
{
public:
	VertexBuffer();
	~VertexBuffer();

	void Reset();

	void SetPositions(const std::vector<glm::vec3>& positions);
	void SetNormals(const std::vector<glm::vec3>& normals);
	void SetColors(const std::vector<glm::vec3>& colors);
	void SetTexcoords(const std::vector<glm::vec2>& texcoords);
	void SetIndices(const std::vector<glm::ivec3>& indices);

	glm::vec3* d_positions;
	glm::vec3* d_colors;
	glm::vec3* d_normals;
	glm::vec2* d_texcoords;

	glm::ivec3* d_indices;

	glm::mat3 rotation;
	glm::vec3 translation;
	int num_positions;
	int num_colors;
	int num_normals;
	int num_texcoords;
	int num_indices;
};

class FrameBuffer
{
public:
	FrameBuffer();
	FrameBuffer(int rows, int cols, float cx, float cy, float fx, float fy);
	~FrameBuffer();

	void Create(int rows, int cols, float cx, float cy, float fx, float fy);
	void Initialize(int rows, int cols);
	void ClearBuffer();
	void Reset();

	//cv::Mat GetImage();
	void GetDepth(float* depth);
	void GetVMap(glm::ivec3* vindices, glm::vec3* vweights, int* findices);
	// z-buffer：每個像素一個 64-bit 值，高 32 位是線性深度的 float 位元，
	// 低 32 位是 payload（面編號或打包的 RGB），用一次 atomicMin 同時決定兩者。
	// 沒有面的像素為 Z_EMPTY。
	unsigned long long* d_z;
	int* d_colors;
	int* d_findices;
	glm::vec3* d_vweights;
	glm::ivec3* d_vindices;

	float* d_depth;
	int row, col;
	float cx, cy, fx, fy;
};

template<class T>
void FreeCudaArray(T* &array, int& num) {
	if (array) {
		cudaFree(array);
		num = 0;
		array = 0;
	}
}

template<class T>
void FreeCudaImage(T* &array, int& row, int& col) {
	if (array) {
		cudaFree(array);
		row = 0;
		col = 0;
		array = 0;
	}
}

#endif
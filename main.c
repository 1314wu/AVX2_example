#include <immintrin.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
/**********************************************************************************
请给出下面函数的avx2优化实现，要求给出main函数测试一致性，保证通过。
**********************************************************************************/
void fwht_8x8_row_pass(const short* src, short* dst, int row, int dpit) {
	short* sptr = (short*)src;
	int j;
	for (j = 0; j < row; j++) {
		int adata[8];
		int bdata[8];
		bdata[0] = sptr[0] + sptr[4];
		bdata[1] = sptr[1] + sptr[5];
		bdata[2] = sptr[2] + sptr[6];
		bdata[3] = sptr[3] + sptr[7];
		bdata[4] = sptr[0] - sptr[4];
		bdata[5] = sptr[1] - sptr[5];
		bdata[6] = sptr[2] - sptr[6];
		bdata[7] = sptr[3] - sptr[7];
		adata[0] = bdata[0] + bdata[2]; // sptr[0] + sptr[4] + sptr[2] + sptr[6];
		adata[1] = bdata[1] + bdata[3]; // sptr[1] + sptr[5] + sptr[3] + sptr[7];
		adata[2] = bdata[0] - bdata[2]; // sptr[0] + sptr[4] - (sptr[2] + sptr[6])
		adata[3] = bdata[1] - bdata[3]; // sptr[1] + sptr[5] - (sptr[3] + sptr[7])
		adata[4] = bdata[4] + bdata[6]; // sptr[0] - sptr[4] + sptr[2] - sptr[6]
		adata[5] = bdata[5] + bdata[7]; // sptr[1] - sptr[5] + sptr[3] - sptr[7]
		adata[6] = bdata[4] - bdata[6]; // sptr[0] - sptr[4] - (sptr[2] - sptr[6])
		adata[7] = bdata[5] - bdata[7]; // sptr[1] - sptr[5] - (sptr[3] - sptr[7])
		dst[0 * dpit] = adata[0] + adata[1]; // sptr[0] + sptr[4] + sptr[2] + sptr[6] + (sptr[1] + sptr[5] + sptr[3] + sptr[7])
		// 0 + 2 + 4 + 6 + 1 + 3 + 5 + 7
		dst[1 * dpit] = adata[0] - adata[1]; // sptr[0] + sptr[4] + sptr[2] + sptr[6] - ( sptr[1] + sptr[5] + sptr[3] + sptr[7])
		// 0 + 2 + 4 + 6 - 1 - 3 - 5 - 7
		dst[2 * dpit] = adata[2] + adata[3]; // sptr[0] + sptr[4] - (sptr[2] + sptr[6]) + (sptr[1] + sptr[5] - (sptr[3] + sptr[7])
		// 0 - 2 + 4 - 6 + 1 - 3 + 5 - 7 
		dst[3 * dpit] = adata[2] - adata[3]; // sptr[0] + sptr[4] - (sptr[2] + sptr[6]) - (sptr[1] + sptr[5] - (sptr[3] + sptr[7]))
		// 0 - 2 + 4 - 6 - 1 + 3 - 5 - 7
		dst[4 * dpit] = adata[4] + adata[5]; // sptr[0] - sptr[4] + sptr[2] - sptr[6] + (sptr[1] - sptr[5] + sptr[3] - sptr[7])
		// 0 + 2 - 4 - 6 + 1 + 3 - 5 - 7
		dst[5 * dpit] = adata[4] - adata[5]; // sptr[0] - sptr[4] + sptr[2] - sptr[6] - (sptr[1] - sptr[5] + sptr[3] - sptr[7])
		// 0 + 2 - 4 - 6 - 1 - 3 + 5 + 7 
		dst[6 * dpit] = adata[6] + adata[7]; // sptr[0] - sptr[4] - (sptr[2] - sptr[6]) + (sptr[1] - sptr[5] - sptr[3] + sptr[7])
		// 0 - 2 - 4 + 6 + 1 - 3 - 5 + 7
		dst[7 * dpit] = adata[6] - adata[7]; // sptr[0] - sptr[4] - (sptr[2] - sptr[6]) - (sptr[1] - sptr[5] - sptr[3] + sptr[7])
		// 0 - 2 - 4 + 6 - 1 + 3 + 5 - 7
		dst++;
		sptr += 8;
	};
};
void fwht_8x8_row_pass_avx2(const short* diff, short* dst, int row, int dpit) {
	int j, jj;
	__m128i r0, r1, r2, r3;
	__m256i sum01, sum23, difference01, difference23;
	__m256i r01, r23, m2;
	__m256i zero8 = _mm256_set1_epi16(0);
	int line0, line1, line2, line3;
	for (j = 0; j < row; j += 4)
	{
		jj = j << 3;
		line0 = j, line1 = j + 1, line2 = j + 2, line3 = j + 3;

		r0 = _mm_loadu_si128((__m128i*)(diff + jj));
		r1 = _mm_loadu_si128((__m128i*)(diff + 8 + jj));
		r2 = _mm_loadu_si128((__m128i*)(diff + 16 + jj));
		r3 = _mm_loadu_si128((__m128i*)(diff + 24 + jj));

		r01 = _mm256_set_m128i(r1, r0);
		r23 = _mm256_set_m128i(r3, r2);
		sum01 = _mm256_hadd_epi16(r01, zero8);
		sum23 = _mm256_hadd_epi16(r23, zero8);
		difference01 = _mm256_hsub_epi16(r01, zero8);
		difference23 = _mm256_hsub_epi16(r23, zero8);


		// m2[j][0]
		m2 = _mm256_hadd_epi16(sum01, sum23);
		m2 = _mm256_hadd_epi16(m2, zero8);
		dst[line0 + 0 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 0 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 0 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 0 * dpit] = _mm256_extract_epi16(m2, 10);
		//m2[j][1]
		m2 = _mm256_hadd_epi16(difference01, difference23);
		m2 = _mm256_hadd_epi16(m2, zero8);
		dst[line0 + 1 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 1 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 1 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 1 * dpit] = _mm256_extract_epi16(m2, 10);
		//m2[j][2]
		m2 = _mm256_hsub_epi16(sum01, sum23);
		m2 = _mm256_hadd_epi16(m2, zero8);
		dst[line0 + 2 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 2 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 2 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 2 * dpit] = _mm256_extract_epi16(m2, 10);
		//m2[j][3]
		m2 = _mm256_hsub_epi16(difference01, difference23);
		m2 = _mm256_hadd_epi16(m2, zero8);
		dst[line0 + 3 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 3 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 3 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 3 * dpit] = _mm256_extract_epi16(m2, 10);
		//m2[j][4]
		m2 = _mm256_hadd_epi16(sum01, sum23);
		m2 = _mm256_hsub_epi16(m2, zero8);
		dst[line0 + 4 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 4 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 4 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 4 * dpit] = _mm256_extract_epi16(m2, 10);
		//m2[j][5]
		m2 = _mm256_hadd_epi16(difference01, difference23);
		m2 = _mm256_hsub_epi16(m2, zero8);
		dst[line0 + 5 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 5 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 5 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 5 * dpit] = _mm256_extract_epi16(m2, 10);
		//m2[j][6]
		m2 = _mm256_hsub_epi16(sum01, sum23);
		m2 = _mm256_hsub_epi16(m2, zero8);
		dst[line0 + 6 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 6 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 6 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 6 * dpit] = _mm256_extract_epi16(m2, 10);
		//m2[j][7]
		m2 = _mm256_hsub_epi16(difference01, difference23);
		m2 = _mm256_hsub_epi16(m2, zero8);
		dst[line0 + 7 * dpit] = _mm256_extract_epi16(m2, 0);
		dst[line2 + 7 * dpit] = _mm256_extract_epi16(m2, 2);
		dst[line1 + 7 * dpit] = _mm256_extract_epi16(m2, 8);
		dst[line3 + 7 * dpit] = _mm256_extract_epi16(m2, 10);

	}
}

int main() {
	clock_t          tm_start;
	clock_t          tm_c;
	clock_t          tm_avx2;
	short  diff[64] = { 0 };
	short  dst_c[64] = { 0 };
	short  dst_avx2[64] = { 0 };
	const long unsigned int times = 2000000;
	srand(clock() % 1000);
	for (int i = 0; i < sizeof(diff) / sizeof(short); ++i) {
		diff[i] = rand() & 0xffff;
		if ((rand() & 1) == 1) {
			diff[i] = -diff[i];
		}
	}
#if 0
	printf("diff: \n");
	for (int i = 0; i < sizeof(diff) / sizeof(short); ++i) {
		printf("%d\t", diff[i]);
	}
	printf("\n");
#endif
	tm_start = clock();	
	for (int i = 0; i < times; i++) {
		fwht_8x8_row_pass(diff, dst_c, 8, 8);
	}
	tm_c = clock() - tm_start;

	tm_start = clock();
	for (int i = 0; i < times; i++) {
		fwht_8x8_row_pass_avx2(diff, dst_avx2, 8, 8);
	}
	tm_avx2 = clock() - tm_start;

	for (int i = 0; i < sizeof(dst_c) / sizeof(short); ++i) {
		if (dst_c[i] != dst_avx2[i]) {
			printf("Unit Test failed at: %d\n",i);
			return -1;
		}
	}
	
	printf("Unit Test Is OK...\n");	
	printf("Time Cost: \nC: %d ms\navx2: %d ms\n", tm_c, tm_avx2);
	return 0;
}
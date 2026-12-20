MFEM_DIR ?= ../..
MFEM_BUILD_DIR ?= ../..
MFEM_INSTALL_DIR ?= ../../mfem
SRC = $(if $(MFEM_DIR:../..=),$(MFEM_DIR)/miniapps/meshfree/,)
CONFIG_MK = $(or $(wildcard $(MFEM_BUILD_DIR)/config/config.mk),\
   $(wildcard $(MFEM_INSTALL_DIR)/share/mfem/config.mk))

MFEM_LIB_FILE = mfem_is_not_built
-include $(CONFIG_MK)

.DEFAULT_GOAL := all
SEARCH_SOURCES = common/point_set.cpp common/point_search.cpp common/tiled_point_search.cpp \
                 common/grid_point_search.cpp common/morton_point_search.cpp
RBF_SOURCES = common/point_space.cpp common/local_rbf.cpp common/rbf_spectrum.cpp
SOURCES = meshfree.cpp poisson_pilot.cpp common/collocation.cpp common/fem_point_search.cpp \
          $(SEARCH_SOURCES) $(RBF_SOURCES) \
          tests/data_tests.cpp tests/fem_search_tests.cpp tests/cloud_tests.cpp tests/rbf_fd_tests.cpp \
          tests/point_space_tests.cpp tests/contract_tests.cpp
OBJECTS = $(SOURCES:.cpp=.o)
DEPENDENCIES = $(OBJECTS:.o=.d)
BENCH_OBJECTS = benchmarks/neighbor_search.o benchmarks/evaluate_reuse.o benchmarks/support_graph.o benchmarks/tiled_replay.o
MESHFREE_THREAD_FLAGS ?= $(if $(filter -x=cu,$(MFEM_FLAGS)),-Xcompiler=-pthread,-pthread)

ifeq ($(MFEM_USE_DOUBLE)$(MFEM_USE_LAPACK),YESYES)
ifeq ($(MFEM_USE_CUDA),YES)
   MESHFREE_SOLVER_LIBS = -lcusolver
else ifeq ($(MFEM_USE_HIP),YES)
   MESHFREE_SOLVER_LIBS = -lrocsolver -lrocblas
endif
endif

.SUFFIXES:
.PHONY: all clean clean-build meshfree-test-seq meshfree-test-par
.NOTPARALLEL: test-par-YES

all: meshfree

meshfree: $(OBJECTS) $(MFEM_LIB_FILE)
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $(OBJECTS) -o $@ $(MFEM_LIBS) $(MESHFREE_SOLVER_LIBS) $(MESHFREE_THREAD_FLAGS)

meshfree-neighbor-bench: benchmarks/neighbor_search.o $(SEARCH_SOURCES:.cpp=.o) $(MFEM_LIB_FILE)
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $(filter %.o,$^) -o $@ $(MFEM_LIBS) $(MESHFREE_THREAD_FLAGS)

meshfree-graph-bench: benchmarks/support_graph.o $(SEARCH_SOURCES:.cpp=.o) $(MFEM_LIB_FILE)
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $(filter %.o,$^) -o $@ $(MFEM_LIBS) $(MESHFREE_THREAD_FLAGS)

meshfree-replay-bench: benchmarks/tiled_replay.o $(SEARCH_SOURCES:.cpp=.o) $(MFEM_LIB_FILE)
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $(filter %.o,$^) -o $@ $(MFEM_LIBS) $(MESHFREE_THREAD_FLAGS)

ifeq ($(MFEM_USE_DOUBLE)$(MFEM_USE_LAPACK),YESYES)
meshfree-evaluate-bench: benchmarks/evaluate_reuse.o $(SEARCH_SOURCES:.cpp=.o) $(RBF_SOURCES:.cpp=.o) $(MFEM_LIB_FILE)
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $(filter %.o,$^) -o $@ $(MFEM_LIBS) $(MESHFREE_SOLVER_LIBS) $(MESHFREE_THREAD_FLAGS)
endif

$(OBJECTS) $(BENCH_OBJECTS): %.o: $(SRC)%.cpp $(MFEM_LIB_FILE) $(CONFIG_MK) $(SRC)makefile
	@mkdir -p $(dir $@)
	$(MFEM_CXX) $(MFEM_FLAGS) $(MESHFREE_THREAD_FLAGS) -I$(MFEM_DIR) -MMD -MP -c $< -o $@

-include $(DEPENDENCIES) $(BENCH_OBJECTS:.o=.d)

MFEM_TESTS = MESHFREE
SEQ_MESHFREE = meshfree
ifeq ($(MFEM_USE_MPI),YES)
   PAR_MESHFREE = meshfree
endif
include $(MFEM_TEST_MK)

MESHFREE_MPI_NP ?= 2
RUN_MPI = $(MFEM_MPIEXEC) $(MFEM_MPIEXEC_NP) $(MESHFREE_MPI_NP)

meshfree-test-seq: meshfree
	@$(call mfem-test,meshfree,,meshfree CPU,--smoke identity --device cpu,YES)
	@$(call mfem-test,meshfree,,meshfree debug,--smoke identity --device debug,YES)
	@$(call mfem-test,meshfree,,meshfree data,--smoke data --device cpu,YES)
	@$(call mfem-test,meshfree,,meshfree data debug,--smoke data --device debug,YES)
	@$(call mfem-test,meshfree,,meshfree FEM search,--smoke fem-search --device cpu,YES)
	@$(call mfem-test,meshfree,,meshfree FEM search debug,--smoke fem-search --device debug,YES)
	@$(call mfem-test,meshfree,,meshfree point space,--smoke point-space --device cpu,YES)
	@$(call mfem-test,meshfree,,meshfree cloud,--smoke cloud --device cpu,YES)
ifeq ($(MFEM_USE_LAPACK),YES)
	@$(call mfem-test,meshfree,,meshfree LAPACK,--smoke lapack --device cpu,YES)
ifeq ($(MFEM_USE_DOUBLE),YES)
	@$(call mfem-test,meshfree,,meshfree RBF setup,--smoke rbf-setup --device cpu,YES)
	@$(call mfem-test,meshfree,,meshfree RBF-FD,--smoke rbf-fd --device cpu,YES)
	@$(call mfem-test,meshfree,,meshfree Poisson pilot,--problem poisson --device cpu,YES)
endif
endif

meshfree-test-par: meshfree
	@$(call mfem-test,meshfree,$(RUN_MPI),meshfree MPI,--smoke mpi --expected-ranks $(MESHFREE_MPI_NP) --device cpu,YES)

$(MFEM_LIB_FILE):
	$(error The MFEM library is not built)

clean: clean-build clean-exec

clean-build:
	rm -f meshfree meshfree-neighbor-bench meshfree-evaluate-bench meshfree-graph-bench meshfree-replay-bench $(OBJECTS) $(DEPENDENCIES) $(BENCH_OBJECTS) $(BENCH_OBJECTS:.o=.d)

# Migration Guide
If migrating from early alphas (0.1 - 0.9) to 1.0.0, note the following breaking changes:
1. OperationGraph interface methods now return List<Tensor> instead of raw Arrays.
2. Device SPI is now mandatory during Tensor creation.

# libninfer_peer_experts.so: the expert cache and the narrow-route calls of a second GPU (peer_experts.cu), and the
# linker's version script that keeps every symbol but the C interface local.
set(ninfer_peer_experts_sources "${CMAKE_CURRENT_LIST_DIR}/peer_experts.cu")
set(ninfer_peer_experts_map "${CMAKE_CURRENT_LIST_DIR}/peer_experts.map")
# In ninfer_ops: offloaded_moe::PeerMissService, the engine's side of the library (it opens it with dlopen).
set(ninfer_peer_miss_service_sources "${CMAKE_CURRENT_LIST_DIR}/peer_miss_service.cpp")

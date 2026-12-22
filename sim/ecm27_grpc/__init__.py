"""The organisers' gRPC policy protocol (ecm27.policy.v1), copied from rocochallenge/ecm2027_sim_track
(commit 9759226, MIT licence, (c) 2026 Robotic Construction Challenge Series):
policy_v1.proto and policy_v1_pb2.py unchanged; PolicyClient below from robofinals/distributed/grpc_policy.py.
Copied rather than imported so the policy image needs nothing from their repo.
"""

import time

import grpc

from . import policy_v1_pb2 as pb

_PATH = "/ecm27.policy.v1.Policy/"


class PolicyClient:
    """Minimal stub. Retry only requests known not to have advanced simulation."""
    MAX_RETRIES = 3

    def __init__(self, channel):
        self._get_observation = channel.unary_unary(_PATH + "GetObservation",
            request_serializer=pb.Empty.SerializeToString, response_deserializer=pb.Transition.FromString)
        self._step = channel.unary_unary(_PATH + "Step",
            request_serializer=pb.ActionBatch.SerializeToString, response_deserializer=pb.Transition.FromString)

    @staticmethod
    def _invoke(call, request, *, timeout, step):
        for attempt in range(PolicyClient.MAX_RETRIES + 1):
            try:
                return call(request, timeout=timeout)
            except grpc.RpcError as exc:
                if step:
                    # This exact server rejection occurs before enqueuing any action.
                    safe = (exc.code() == grpc.StatusCode.RESOURCE_EXHAUSTED and
                            exc.details() == "another request is in progress")
                else:
                    safe = exc.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED,
                                          grpc.StatusCode.RESOURCE_EXHAUSTED)
                if not safe or attempt >= PolicyClient.MAX_RETRIES:
                    raise
                time.sleep(0.1 * (2 ** attempt))

    def get_observation(self, request, *, timeout=None):
        return self._invoke(self._get_observation, request, timeout=timeout, step=False)

    def step(self, request, *, timeout=None):
        return self._invoke(self._step, request, timeout=timeout, step=True)


__all__ = ["PolicyClient", "pb"]

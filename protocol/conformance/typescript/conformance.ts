import helloRequest from "../../schema/v2/fixtures/hello.request.json";
import helloResponse from "../../schema/v2/fixtures/hello.response.json";
import pingRequest from "../../schema/v2/fixtures/ping.request.json";
import pingResponse from "../../schema/v2/fixtures/ping.response.json";
import cancelRequest from "../../schema/v2/fixtures/cancel.request.json";
import cancelResponse from "../../schema/v2/fixtures/cancel.response.json";
import resumeRequest from "../../schema/v2/fixtures/resume.request.json";
import resumeResponse from "../../schema/v2/fixtures/resume.response.json";
import updateRequest from "../../schema/v2/fixtures/update.request.json";
import updateResponse from "../../schema/v2/fixtures/update.response.json";
import errorResponse from "../../schema/v2/fixtures/error.response.json";
import coreUpdated from "../../schema/v2/fixtures/event.core.updated.json";

import type {
  CancelParams,
  CancelResult,
  CoreUpdatedEvent,
  ErrorFrame,
  EventFrame,
  HelloParams,
  HelloResult,
  PingParams,
  PingResult,
  RequestFrame,
  ResumeParams,
  ResumeResult,
  SuccessFrame,
  UpdateParams,
  UpdateResult,
} from "../../generated/types";

export const requests: RequestFrame[] = [
  helloRequest,
  pingRequest,
  cancelRequest,
  resumeRequest,
  updateRequest,
];

export const successes: SuccessFrame[] = [
  helloResponse,
  pingResponse,
  cancelResponse,
  resumeResponse,
  updateResponse,
];

export const errors: ErrorFrame[] = [errorResponse];
export const events: EventFrame[] = [coreUpdated];

export const helloParams: HelloParams = helloRequest.params;
export const helloResult: HelloResult = helloResponse.result;
export const pingParams: PingParams = pingRequest.params;
export const pingResult: PingResult = pingResponse.result;
export const cancelParams: CancelParams = cancelRequest.params;
export const cancelResult: CancelResult = cancelResponse.result;
export const resumeParams: ResumeParams = resumeRequest.params;
export const resumeResult: ResumeResult = resumeResponse.result;
export const updateParams: UpdateParams = updateRequest.params;
export const updateResult: UpdateResult = updateResponse.result;
export const coreUpdatedEvent: CoreUpdatedEvent = coreUpdated.event;

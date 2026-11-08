// The core's own picture stage (IPC 1.7): the LTX 2.5 video VAE's encoder (ltx25_video_encoder.hpp) over the pictures a job carries, as the text stage is the Gemma 4
// encoder over the prompt's ids. The gateway no longer needs a torch child to turn a picture into a latent: it prepares the picture's PIXELS at the two stage sizes (the
// engine's own resizing and cropping, which is image work, not model work) and the core encodes them with the checkpoint's own padding, on the job's context, after the
// job's progress and cancel hooks exist. What comes out is the StagedPicture a gateway-staged latent file would have been read into (ltx25_pipeline.hpp), so the stages
// that hold the first frame and guide the last one do not know the difference.
//
// The file (GenerateSpec::first_frame_pixels for image_start, end_frame_pixels for image_end): safetensors, two float32 tensors, one for each stage's pixel size:
//   "stage_1"  [1, height / 2, width / 2, 3]
//   "stage_2"  [1, height, width, 3]
// where height x width are the job's output pixels (multiples of 64 on this route) and the leading axis of 1 may be left out. A picture is [frames, height, width,
// channels], channels last (R, G, B), rows top to bottom, which is what an image library hands over without a transpose and what the encoder takes. The values are
// what the engine's load_image_conditioning leaves before it encodes: the picture after it was resized and centre-cropped to the stage's size, as 8-bit values
// v / 127.5 - 1, so every value is in [-1, 1] (the encoder rounds them to its activation type, as the engine's bfloat16 tensor holds them). A value that is not
// finite or lies outside [-1, 1] is refused by name: it is a preparation that went wrong, and the encoder would carry it into the clip.
//
// The encode itself is ltx25::VideoEncoder with the checkpoint's own zero padding (docs/AMD_LINUX_CELL.md section 2.8 has what the worker route's reflect padding cost).
// The encoder's weights (about 0.64 GB in bfloat16) are made once for the job's pictures and given back, on every way out, before the transformer is read.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_pipeline.hpp"
#include "zethus/core/ltx25_video_encoder.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// One picture's pixels at the two stage sizes, as the file holds them: [height, width, 3] row-major, values in [-1, 1].
struct PicturePixels {
  std::vector<float> stage_1;  // height / 2 x width / 2
  std::vector<float> stage_2;  // height x width
};

// Reads the staged pixels of a job whose output is `height` x `width` pixels. Whatever does not fit is refused by name: a file that is not there, one with no such
// tensor, a tensor that is not float32, one whose shape is not the job's, a value that is not finite or is outside [-1, 1].
Result<PicturePixels> read_staged_pixels(const std::filesystem::path& path, std::uint32_t height, std::uint32_t width);

// What the stage did, for the receipt and the log.
struct PictureStageFacts {
  struct Encoded {
    double stage_1_seconds{0.0};  // the encode of the picture at the stage-1 size
    double stage_2_seconds{0.0};  // and at the stage-2 size
  };
  std::optional<Encoded> first;  // the first frame's picture, when the job had one
  std::optional<Encoded> last;   // and the last frame's
  std::uint32_t pictures{0};     // how many of them
  DType activation{DType::BF16};
  std::uint64_t weight_bytes{0};  // the encoder's weights on the device while the stage ran
  double made_seconds{0.0};       // opening the checkpoint and making the encoder (uploading its weights)
  double seconds{0.0};            // the whole stage
};

// The latent of one picture's pixels `[height, width, 3]` through a made encoder, in the token order a FrameCondition takes: [height / S x width / S, latent channels],
// token (y * W + x), channel fastest (S is the encoder's spatial scale, 32 for the 22B model; a single frame's latent is already in this order). `cancel` (null: nothing to
// ask) is the encode's cancel hook. InvalidArgument names an extent the encoder cannot take.
Result<std::vector<float>> encode_picture_pixels(VideoEncoder& encoder, std::span<const float> pixels, std::uint32_t height, std::uint32_t width,
                                                 const std::function<bool()>* cancel = nullptr, double* seconds = nullptr);

// The pictures a job carries, encoded and made into the conditions the pipeline takes (as read_job_pictures makes them from staged latents): the first frame's
// (a FrameCondition held at latent frame 0) and the last frame's (a KeyframeCondition guiding pixel frame frames - 1), each at the job's denoising_strength (0 is "not
// set": 1), each judged against the job's grid. `width` x `height` are the job's output pixels and `frames` its output frames; `channels` is the video stream's latent
// channels (the encoder must make that many). `cancelled` is asked before every operation of the encode (a true ends the call with Errc::Cancelled). Errors come back as
// "the first frame's picture: ..." or "the last frame's picture: ...".
Result<JobPictures> encode_job_pictures(VideoEncoder& encoder, const std::optional<PicturePixels>& first, const std::optional<PicturePixels>& last, std::uint32_t width,
                                        std::uint32_t height, std::uint32_t frames, std::uint32_t channels, double denoising_strength,
                                        const std::function<bool()>& cancelled = {}, PictureStageFacts* facts = nullptr);

// The whole stage from the checkpoint: opens `video_vae_file` (the family's video_vae component, which holds the encoder beside the decoder), makes the encoder on
// `context` in `activation` (`plan` null: the 22B model's, ltx25_video_encoder_plan(); a test passes a small one over a small file), encodes the pictures and gives the
// encoder's device memory back before it returns, on every way out. This is the function the core's job engine runs, the real-checkpoint test judges and the
// direct-drive harness conditions its references on: one code path.
Result<JobPictures> encode_job_pictures(host::Context& context, const std::filesystem::path& video_vae_file, DType activation, const std::optional<PicturePixels>& first,
                                        const std::optional<PicturePixels>& last, std::uint32_t width, std::uint32_t height, std::uint32_t frames, std::uint32_t channels,
                                        double denoising_strength, const std::function<bool()>& cancelled = {}, PictureStageFacts* facts = nullptr,
                                        const VideoEncoderPlan* plan = nullptr);

}  // namespace zethus::ltx25

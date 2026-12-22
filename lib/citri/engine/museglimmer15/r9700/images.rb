require_relative 'base'
require 'digest'
require 'etc'
require_relative 'native'
require_relative 'gguf'

class Citri::Engine::MuseGlimmer15::R9700
  # Images encoded with the model's mmproj. In a prompt, each image token has
  # a negative ID that is unique per image and token, so that prompt reuse
  # compares images by content. The model sees <|image_pad|> in their place.
  class Images
    TOKEN = 248056 # <|image_pad|>
    SPAN = 1 << 16 # the most tokens one image may have
    Image = Struct.new(:index, :embeddings, :positions, :n_pos, :count)

    def self.image?(id) = id.negative?
    def self.plain(ids) = ids.map { |id| id.negative? ? TOKEN : id }

    # The GPU memory the encoder takes beside its weights (the file), with
    # some room: buffers for the largest image (1,024 tokens), measured at
    # 329 MiB with the pinned llama.cpp, and 9 MiB more for the weights.
    GPU_EXTRA = 400 * 2**20
    # The projector shape that GPU_EXTRA was measured for.
    GPU_SHAPE = {'projector_type' => 'muse-glimmer-1.5', 'image_size' => 896, 'patch_size' => 14,
                 'spatial_merge_size' => 2, 'embedding_length' => 1536}.freeze

    # The GPU memory that encoding mmproj takes there, or nil if its shape is
    # not the one measured (it then encodes on the CPU).
    def self.gpu_bytes(mmproj)
      meta = GGUF.new(mmproj).metadata
      return unless GPU_SHAPE.all? { |key, value| meta["clip.vision.#{key}"] == value }
      File.size(mmproj) + GPU_EXTRA
    end

    # gpu: encode on a GPU if the projector's shape allows (see gpu_bytes).
    # The encoder then opens there when an image first needs it, after
    # gate.call(gpu_bytes) makes room or raises, and close_gpu closes it.
    # Until gpu_address is set, and on the CPU, it opens now.
    attr_reader :gpu_bytes
    attr_accessor :gate

    def initialize(mmproj, vocab, width, threads: Etc.nprocessors, budget: 1024**3, gpu: false)
      @mmproj, @vocab, @threads = mmproj, vocab, threads
      @gpu_bytes = self.class.gpu_bytes(mmproj) if gpu
      @handle = Vision.native_open(mmproj, vocab, width, threads, nil) unless @gpu_bytes
      @width, @budget = width, budget
      @by_digest, @by_index = {}, {}
      @next = 0
      @lock = Mutex.new
    end

    def gpu? = !!@gpu_bytes

    # The PCI address of the GPU to encode on.
    attr_writer :gpu_address

    # Whether the encoder is open on the GPU.
    def gpu_open? = !!(@gpu_bytes && @handle)

    # Closes the encoder on the GPU (true if it was open).
    def close_gpu
      return false unless gpu_open?
      Vision.close(@handle)
      @handle = nil
      true
    end

    def close
      Vision.close(@handle) if @handle
      @handle = nil
    end

    # The token IDs that stand for an image, encoding it unless it is known.
    def ids(bytes)
      image = @lock.synchronize do
        digest = Digest::SHA256.digest(bytes)
        @by_digest[digest] ||= begin
          open_encoder
          embeddings, positions, n_pos, = Vision.encode(@handle, bytes)
          count = embeddings.bytesize / (@width*4)
          raise ArgumentError, 'image has too many tokens' if count >= SPAN
          image = Image.new(@next, embeddings, positions.unpack('L*').each_slice(3).to_a, n_pos, count)
          @next += 1
          @by_index[image.index] = image
          evict
          image
        end
      end
      Array.new(image.count) { |i| -(1 + image.index*SPAN + i) }
    end

    def fetch(id)
      n = -id - 1
      image = @by_index.fetch(n / SPAN) { raise KeyError, 'image is no longer cached' }
      [image, n % SPAN]
    end

    # The embedding row of one image token.
    def row(id)
      image, i = fetch(id)
      image.embeddings.byteslice(i*@width*4, @width*4)
    end

    private

    def open_encoder
      return if @handle
      raise 'the GPU to encode images on is not known yet' unless @gpu_address
      @gate&.call(@gpu_bytes)
      @handle = Vision.native_open(@mmproj, @vocab, @width, @threads, @gpu_address)
    end

    def evict
      while @by_index.size > 1 && @by_index.sum { |_,image| image.embeddings.bytesize } > @budget
        index, = @by_index.first
        @by_index.delete(index)
        @by_digest.delete_if { |_,image| image.index == index }
      end
    end
  end

  # Rotary positions of the tokens in a sequence. Text advances one position
  # per token with t == h == w. An image starts at the next position, gives
  # its tokens (t, h, w) offsets from there, and advances by its n_pos.
  class RotaryPositions
    WORDS = 5 # per slot: t, h, w, then the next position and the image base after it

    attr_reader :ids

    def initialize(images = nil)
      @images = images
      @table = +''.b
      @ids = []
    end

    def size = @ids.size

    # In place: a verification round drops a few rows from a table that grows
    # with the context, which a copy of the rest would make O(context).
    def truncate(n)
      @table.bytesplice(n*WORDS*4..., '') if @table.bytesize > n*WORDS*4
      @ids.slice!(n..)
    end

    # Follow a token history, keeping the common prefix.
    def sync(tokens)
      n = 0
      n += 1 while n < size && n < tokens.size && @ids[n] == tokens[n]
      truncate(n)
      append(tokens.drop(n))
    end

    # Add tokens and return their words for the graph: per token its own
    # (t, h, w), then that of the first member of the four-key pool it ends.
    def append(ids)
      slot = size
      upcoming, base = slot.zero? ? [0,0] : @table.byteslice((slot-1)*WORDS*4+12,8).unpack('L2')
      return append_text(ids, slot, upcoming, base) unless ids.any?(&:negative?)
      ids.each do |id|
        if id.negative?
          raise ArgumentError, 'image tokens need an image encoder' unless @images
          image, i = @images.fetch(id)
          base = upcoming if i.zero?
          t, h, w = image.positions.fetch(i)
          triple = [base+t, base+h, base+w]
          upcoming = base+image.n_pos if i == image.count-1
        else
          triple = [upcoming]*3
          upcoming += 1
        end
        @table << (triple + [upcoming, base]).pack('L5')
      end
      @ids.concat(ids)
      words(slot, ids.size)
    end

    # Text only: each token's (t, h, w) is the next position, so the rows are
    # built from one range without the general path's per-token pack,
    # byteslice and unpack (about 90 ms for a 65,024-token prefill, now 60).
    def append_text(ids, slot, upcoming, base)
      return ''.b if ids.empty?
      n = ids.size
      t = (upcoming...upcoming+n).to_a
      @table << t.zip(t, t, t.map(&:succ), Array.new(n, base)).flatten!.pack('L*')
      @ids.concat(ids)
      # Per token: (u, u, u), then the first member of the pool it ends: three
      # tokens earlier, from the table when that falls before this chunk.
      first = t.each_with_index.map do |u, j|
        s = slot + j
        next [u, u, u] unless s % 4 == 3
        j >= 3 ? [u-3, u-3, u-3] : triple(s-3)
      end
      t.zip(first).flat_map { |u, f| [u, u, u, *f] }.pack('L*')
    end

    def words(slot, count)
      (slot...slot+count).map do |s|
        own = triple(s)
        own + (s % 4 == 3 ? triple(s-3) : own)
      end.flatten.pack('L*')
    end

    private

    def triple(slot) = @table.byteslice(slot*WORDS*4, 12).unpack('L3')
  end
end

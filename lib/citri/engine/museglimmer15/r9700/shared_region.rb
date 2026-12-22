require 'delegate'
require_relative 'base'
require_relative 'compute'

class Citri::Engine::MuseGlimmer15::R9700
  # Device memory that the verifier groups' prefill workspaces and the
  # drafter's arena use in turn, when the card cannot hold both: what only
  # each group's prefill reads (MuseVerifierGraph#prefill_ranges) sits at
  # its own offset, and the drafter's whole arena over all of them. The verifier
  # restores its spans' parameters before it prefills, and the drafter its
  # arena (from a host image) before it decodes; ResidentDrafter keeps track.
  class SharedRegion
    # The bytes that sharing saves, the region (Compute::Region) and its
    # size, known once the first arena is placed.
    attr_reader :saved_bytes, :region, :bytes

    # The sparse page that the estimate assumes (RADV's on RDNA3).
    PAGE = 4096

    # The device memory a shared region adds to the arenas' own, which then
    # exclude the groups' shared ranges: the region less those ranges.
    def self.extra_bytes(verifiers, drafter, page = PAGE)
      shared = verifiers.sum { |g| shared_ranges(g, page).sum(&:last) }
      [shared, (drafter.arena_bytes+page-1)/page*page].max - shared
    end

    # A group's byte ranges in the region: its prefill ranges, page-aligned.
    def self.shared_ranges(graph, page)
      graph.prefill_ranges.filter_map do |first, last|
        start, stop = (first*4+page-1)/page*page, last*4/page*page
        [start, stop-start] if stop > start
      end
    end

    def initialize(verifiers, drafter)
      @verifiers, @drafter = verifiers, drafter
      verifiers.each(&:check_prefill_ranges)
    end

    # Before graph's upload: binds its part of the arena to the region.
    def place(graph, ctx, lifetime)
      raise ArgumentError, 'a shared region needs a lifetime' unless lifetime
      layout(ctx, lifetime) unless @region
      offset, ranges = @placements[graph]
      return unless ranges
      Compute.check(Compute.place_in_region(ctx, @region, offset, ranges.flatten.pack('Q*')))
    end

    # After graph's upload: the host image of what the other users overwrite.
    def keep(graph, ctx)
      ranges = if graph.equal?(@drafter)
                 [[0, (graph.temporaries_base || graph.arena_bytes/4)*4]]
               else
                 graph.prefill_image_ranges
               end
      Compute.check(Compute.keep_image(ctx, ranges.flatten.pack('Q*'))) if @placements[graph]
    end

    private

    def layout(ctx, lifetime)
      page = Compute.region_alignment(ctx)
      raise 'the GPU cannot bind memory sparsely' if page.zero?
      @placements = {}
      at = 0
      @verifiers.each do |g|
        ranges = self.class.shared_ranges(g, page)
        next if ranges.empty?
        g.shared_spans = g.prefill_ranges
        @placements[g] = [at, ranges]
        at += ranges.sum(&:last)
      end
      @placements[@drafter] = [0, [[0, @drafter.arena_bytes]]]
      @saved_bytes = at
      @bytes = [at, (@drafter.arena_bytes+page-1)/page*page].max
      region = @region = Compute.create_region(ctx, @bytes)
      lifetime.defer { Compute.free_region(region) }
    end
  end

  # amdgpu's count of the VRAM in use on the GPU at a PCI address, which
  # drops some time after memory is freed: before memory goes to another
  # user, wait until the count shows the freeing.
  class VRAMCounter
    # What the count may stay above the expected value by (the driver's
    # and other processes' allocations meanwhile).
    SLACK = 64 * 2**20
    TIMEOUT = 2.0
    attr_reader :address

    def initialize(address)
      @address = address
      path = "/sys/bus/pci/devices/#{address}/mem_info_vram_used"
      @path = path if address && File.readable?(path)
    end

    def used = @path ? File.read(@path).to_i : 0

    # Waits until the block accepts the count, or TIMEOUT.
    def wait
      return unless @path
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + TIMEOUT
      until yield(used)
        if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
          warn 'warning: freed GPU memory has not come back yet'
          return
        end
        sleep 0.005
      end
    end
  end

  # The drafter of a shared region, for the prompt cache: out of the region
  # while the target prefills (its K/V rings saved), back before decoding.
  # deferred holds the positions first...last whose features wait in the
  # target's feature ring. A snapshot taken while they wait resets the
  # drafter on restore (the core documents this for intermediate segments).
  class ResidentDrafter < SimpleDelegator
    RESET = [[].freeze, :reset].freeze
    attr_accessor :deferred

    def initialize(draft)
      super
      @resident = true
      @saved = nil
      @deferred = nil
    end

    def resident? = @resident

    def snapshot
      return __getobj__.snapshot if @resident
      return RESET if !@saved || (@deferred && @deferred.first < @deferred.last)
      @saved
    end

    def rewind(snapshot)
      snapshot = nil if snapshot&.last == :reset
      @deferred = nil
      @resident ? __getobj__.rewind(snapshot) : @saved = snapshot
    end

    def flush_injection
      __getobj__.flush_injection if @resident
    end

    # The rings at the deferred range's start no longer reach it.
    def forget_rings
      @saved = nil
    end

    def evict
      return unless @resident
      __getobj__.flush_injection
      @saved = __getobj__.snapshot
      @resident = false
    end

    def restore
      return if @resident
      __getobj__.restore_image
      __getobj__.rewind(@saved)
      @saved = nil
      @resident = true
    end
  end
end

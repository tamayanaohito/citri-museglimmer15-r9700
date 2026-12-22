ext = 'ext/citri/engine/museglimmer15/r9700'

Gem::Specification.new do |s|
  s.name = 'citri-museglimmer15-r9700'
  s.version = '0.1.0'
  s.summary = 'Citri engine for Muse Glimmer 1.5 on the Radeon AI PRO R9700 (Vulkan, RDNA4)'
  s.description = 'Installing builds the engine: it fetches the pinned llama.cpp commit and needs Git, CMake, ' \
                  'C and C++ compilers with OpenMP, Vulkan headers and loader, and shaderc 2025.2 or newer.'
  s.authors = ['tamayanaohito', 'Kazuho Oku (original engine)']
  s.license = 'MIT'
  s.homepage = 'https://github.com/tamayanaohito/citri-museglimmer15-r9700'
  s.metadata = {'source_code_uri' => 'https://github.com/tamayanaohito/citri-museglimmer15-r9700'}
  s.required_ruby_version = '>= 3.2'
  raise "Run rake gem to pin the submodules in #{ext}/submodules.pin" unless File.file?("#{ext}/submodules.pin")
  s.files = Dir['lib/**/*.rb', "#{ext}/**/*", 'shaders/**/*', 'src/**/*', 'Rakefile', 'LICENSE', 'README.md']
  s.extensions = ["#{ext}/extconf.rb"]
  s.add_dependency 'citri', '~> 0.1.3'
  # gem install runs rake compile.
  s.add_dependency 'rake', '~> 13.0'
end
